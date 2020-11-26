# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Checkpoint related classes and functions."""

import os

import threading
import numpy as np
from mindspore.common.tensor import Tensor
from mindspore.train.serialization import _save_graph
from mindspore.train.callback._checkpoint import ModelCheckpoint


class SaveBest(ModelCheckpoint):
    """
    The save best checkpoint callback class.

    It is called to combine with train process and save the best model and network parameters after training.

    Args:
        prefix (str): The prefix name of checkpoint files. Default: "CKP".
        directory (str): The path of the folder which will be saved in the checkpoint file. Default: None.
        config (CheckpointConfig): Checkpoint strategy configuration. Default: None.

    Raises:
        ValueError: If the prefix is invalid.
        TypeError: If the config is not CheckpointConfig type.
    """
    def __init__(self, *args, **kwargs):
        super(SaveBest, self).__init__(*args, **kwargs)
        self._cur_best = None

    def step_end(self, run_context):
        """
        Save the checkpoint at the end of step.

        Args:
            run_context (RunContext): Context of the train running.
        """
        cb_params = run_context.original_args()
        loss = self._get_loss(cb_params)
        # save graph (only once)
        if not self._graph_saved:
            graph_file_name = os.path.join(self._directory, self._prefix + '-graph.meta')
            _save_graph(cb_params.train_network, graph_file_name)
            self._graph_saved = True
        if self._cur_best is None or loss < self._cur_best:
            self._cur_best = loss
            self._save_ckpt(cb_params)

    def end(self, run_context):
        """
        Save the last checkpoint after training finished.

        Args:
            run_context (RunContext._original_args): Original arguments of context of the train running.
        """
        cb_params = run_context.original_args()
        loss = self._get_loss(cb_params)
        if self._cur_best is None or loss < self._cur_best:
            self._cur_best = loss
            _to_save_last_ckpt = True
            self._save_ckpt(cb_params, _to_save_last_ckpt)

        thread_list = threading.enumerate()
        if len(thread_list) > 1:
            for thread in thread_list:
                if thread.getName() == "asyn_save_ckpt":
                    thread.join()

        from mindspore.parallel._cell_wrapper import destroy_allgather_cell
        destroy_allgather_cell()

    def _get_loss(self, cb_params):
        """
        Get loss from callback parameters.

        Args:
            cb_params (RunContext): Context of the train running.
        """
        loss = cb_params.net_outputs
        if isinstance(loss, (tuple, list)):
            if isinstance(loss[0], Tensor) and isinstance(loss[0].asnumpy(), np.ndarray):
                loss = loss[0]
        if isinstance(loss, Tensor) and isinstance(loss.asnumpy(), np.ndarray):
            loss = np.mean(loss.asnumpy())

        return loss

# Copyright 2020-2021 Huawei Technologies Co., Ltd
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
"""TimeMonitor Callback class."""

import time

from mindspore import log as logger
from ._callback import Callback


class TimeMonitor(Callback):
    """
    Monitor the time in training.

    Args:
        data_size (int): Dataset size. Default: None.
        ignore_first_step (bool): Whether or not ignoring the time-consuming of first step. The net execution for the
            first step does the compilation, so it is sometimes necessary to exclude the time-consuming of first step
            from performance statistics. If set to True, the time-consuming of first step will be ignored, so we can't
            get time-consuming if training the net in sink mode, or if the step number for each epoch is less than 2.
            If set to False, we will always get the time-consuming for each epoch, but it will include the compiling
            time for the first epoch. Default: False.
    """

    def __init__(self, data_size=None, ignore_first_step=False):
        super(TimeMonitor, self).__init__()
        self.data_size = data_size
        self.ignore_first_step = ignore_first_step
        self.second_step_begin_time = None

    def step_begin(self, run_context):
        cb_params = run_context.original_args()
        epoch_num = cb_params.cur_epoch_num
        step_num = cb_params.cur_step_num
        if epoch_num == 1 and step_num == 2:
            self.second_step_begin_time = time.time()

    def epoch_begin(self, run_context):
        self.epoch_time = time.time()

    def epoch_end(self, run_context):
        current_time = time.time()
        step_size = self.data_size
        cb_params = run_context.original_args()
        epoch_num = cb_params.cur_epoch_num

        if hasattr(cb_params, "batch_num"):
            batch_num = cb_params.batch_num
            if isinstance(batch_num, int) and batch_num > 0:
                step_size = cb_params.batch_num

        if not isinstance(step_size, int) or step_size < 1:
            logger.error("data_size must be positive int.")
            return

        epoch_seconds = (current_time - self.epoch_time) * 1000
        step_seconds = epoch_seconds / step_size

        if self.ignore_first_step and epoch_num == 1 and self.second_step_begin_time is not None:
            step_seconds = (current_time - self.second_step_begin_time) * 1000 / (step_size - 1)

        if not (self.ignore_first_step and epoch_num == 1 and self.second_step_begin_time is None):
            print("epoch time: {:5.3f} ms, per step time: {:5.3f} ms".format(epoch_seconds, step_seconds), flush=True)

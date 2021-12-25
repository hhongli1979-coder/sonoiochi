# Copyright 2021 Huawei Technologies Co., Ltd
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
"""Monitor loss and time"""
import time
import numpy as np
from mindspore import Tensor
from mindspore.train.callback import Callback


class Monitor(Callback):
    """
    Monitor loss and time.

    Args:
        lr_init (numpy array): train lr

    Returns:
        None

    Examples:
        >>> Monitor(100,lr_init=Tensor([0.05]*100).asnumpy())
    """

    def __init__(self, lr_init=None, step_num = 231):
        super(Monitor, self).__init__()
        self.lr_init = lr_init
        self.lr_init_len = len(lr_init)
        self.step_num = step_num

    def epoch_begin(self, run_context):
        self.losses = []
        self.epoch_time = time.time()

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()

        epoch_mseconds = (time.time() - self.epoch_time) * 1000
        per_step_mseconds = epoch_mseconds / cb_params.batch_num
        cur_position = (cb_params.cur_epoch_num - 1) * self.step_num + cb_params.cur_step_num -1

        print("epoch : {}, epoch time: {:5.3f}, per step time: {:5.3f}, avg loss: {:5.3f} , lr : {}".format(cb_params.cur_epoch_num,
                                                                                                            epoch_mseconds,
                                                                                                            per_step_mseconds,
                                                                                                            np.mean(self.losses),
                                                                                                            self.lr_init[cur_position]))

    def step_begin(self, run_context):
        self.step_time = time.time()

    def step_end(self, run_context):
        """step end"""
        cb_params = run_context.original_args()

        step_loss = cb_params.net_outputs

        if isinstance(step_loss, (tuple, list)) and isinstance(step_loss[0], Tensor):
            step_loss = step_loss[0]
        if isinstance(step_loss, Tensor):
            step_loss = np.mean(step_loss.asnumpy())

        self.losses.append(step_loss)
<<<<<<< HEAD
import time
import mindspore.nn as nn
from mindspore.nn import Momentum, SoftmaxCrossEntropyWithLogits
from mindspore import Model, context, save_checkpoint
from mindspore.train.callback import Callback, LossMonitor
=======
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
"""
custom callback
"""
from mindspore.train.callback import Callback
>>>>>>> fcdb695dcc... fix


class LossCallback(Callback):
    """StopAtTime"""

    def __init__(self, bach_size):
        """init"""
        super(LossCallback, self).__init__()
        self.bach_size = bach_size

    def begin(self, run_context):
        cb_params = run_context.original_args()
        batch_num = cb_params.batch_num
        epoch_num = cb_params.epoch_num
        device_number = cb_params.device_number
        print("Starting Training : device_number={},per_step_size={},batch_size={}, epoch={}".format(device_number,
                                                                                                     batch_num,
                                                                                                     self.bach_size,
                                                                                                     epoch_num))

    def step_end(self, run_context):
        """step end"""
        cb_params = run_context.original_args()
        cur_epoch_num = cb_params.cur_epoch_num
        cur_step_num = cb_params.cur_step_num
        loss = cb_params.net_outputs[0].asnumpy()
        batch_num = cb_params.batch_num
<<<<<<< HEAD
        if cur_step_num>batch_num:
            cur_step_num=cur_step_num%batch_num+1
=======
        if cur_step_num > batch_num:
            cur_step_num = cur_step_num % batch_num + 1
>>>>>>> fcdb695dcc... fix
        epoch_num = cb_params.epoch_num
        print(
            f"epoch: {cur_epoch_num}/{epoch_num}, step: {cur_step_num}/{batch_num}, loss is {loss}")

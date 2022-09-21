# Copyright 2022 Huawei Technologies Co., Ltd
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
"""EMA related classes and functions."""
from __future__ import absolute_import

import copy
import mindspore.nn as nn
from mindspore.common.tensor import Tensor
from mindspore.common.parameter import ParameterTuple
import mindspore.common.dtype as mstype
from mindspore.common.dtype import Int
from mindspore.train.serialization import save_checkpoint
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.train.callback._callback import Callback
from mindspore._checkparam import Validator

_ema_op = C.MultitypeFuncGraph("_ema_op")
_swap_params_op = C.MultitypeFuncGraph("_swap_params_op")
Assign = P.Assign()
Assign.add_prim_attr("primitive_target", "CPU")
AssignAdd = P.AssignAdd()
AssignAdd.add_prim_attr("primitive_target", "CPU")


@_ema_op.register("Tensor", "Tensor", "Tensor")
def _trainable_weights(decay, ema_weight, weight):
    # For trainable paramters.
    # ema_weight = ema_weight * decay + weight * (1 - decay)
    # usually the value of decay is 0.9999
    if isinstance(ema_weight.dtype, Int):
        Assign(ema_weight, weight)
    else:
        Assign(ema_weight, ema_weight * decay)
        AssignAdd(ema_weight,  weight * (1 - decay))


@_ema_op.register("Tensor", "Tensor")
def _untrainable_weights(ema_weight, weight):
    # For untrainable paramters.
    Assign(ema_weight, weight)


class EmaCallback(Callback):
    def __init__(self, decay=0.9999):
        super(EmaCallback, self).__init__()
        self.decay = decay

    def begin(self, run_context):
        cb_params = run_context.original_args()
        # print("begin ema train")
        if cb_params.optimizer:
            self.ema = EMACell(
                cb_params.optimizer.parameters, ema_decay=self.decay)
        else:
            self.ema = EMACell(cb_params.train_network.trainable_params(),
                               cb_params.train_network.untrainable_params(), self.decay)

    def step_end(self, run_context):
        cb_params = run_context.original_args()
        if cb_params.optimizer:
            self.ema.update(cb_params.optimizer.parameters)
        else:
            self.ema.update(cb_params.train_network.trainable_params(),
                            cb_params.train_network.untrainable_params())

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        epoch_num = cb_params.cur_epoch_num
        step_num = cb_params.cur_step_num
        file_name = "ema/ema-%d_%d" % (epoch_num, step_num)
        save_checkpoint(save_obj=self.ema,
                        ckpt_file_name=file_name)


class EMACell(nn.Cell):
    def __init__(self, trainable_params, untrainable_params=None, ema_decay=0.9999):
        super(EMACell, self).__init__()
        self._trainable_params = ParameterTuple(
            copy.deepcopy(trainable_params))
        if untrainable_params:
            self._untrainable_params = ParameterTuple(
                copy.deepcopy(untrainable_params))
        self._decay = Tensor(ema_decay, mstype.float32)
        # print("ema decay is ", self._decay)
        self.hyper_map = C.HyperMap()

    def update(self, trainable_params, untrainable_params=None):
        self.hyper_map(F.partial(_ema_op, self._decay),
                       self._trainable_params, trainable_params)
        if untrainable_params:
            # print("have untrainable")
            self.hyper_map(_ema_op, self._trainable_params, untrainable_params)

    def swap_params(self, trainable_params, untrainable_params=None):
        self.hyper_map(_swap_params_op, self._trainable_params,
                       trainable_params)
        if untrainable_params:
            self.hyper_map(_swap_params_op,
                           self._untrainable_params, untrainable_params)


class EMAConfig():
    '''
    save_checkpoint_steps: 保存模型的步数
    keep_checkpoint_max: 模型的最多保存个数
    train_val: 训练时计算loss
    save_path: 保存路径
    '''

    def __init__(self,
                 save_checkpoint_steps=1,
                 keep_checkpoint_max=5,
                 train_eval=False):

        if save_checkpoint_steps is not None:
            save_checkpoint_steps = Validator.check_non_negative_int(
                save_checkpoint_steps)
        if keep_checkpoint_max is not None:
            keep_checkpoint_max = Validator.check_non_negative_int(
                keep_checkpoint_max)

        Validator.check_bool(train_eval)


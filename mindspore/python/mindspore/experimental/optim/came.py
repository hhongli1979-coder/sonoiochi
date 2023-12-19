# Copyright 2023 Huawei Technologies Co., Ltd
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
"""CAME"""
from __future__ import absolute_import

from mindspore.log import logging
from mindspore.common.initializer import initializer
# from mindspore.ops.operations import _inner_ops as P
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.common.tensor import Tensor
from mindspore import _checkparam as validator
from mindspore.nn.optim.optimizer import Optimizer

_came_opt = C.MultitypeFuncGraph("came_opt")

@_came_opt.register("Float", "Float", "Float", "Float", "Float", "Float", "Bool", "Float", "Tensor", "Tensor",
                    "Tensor", "Tensor", "Tensor", "Tensor", "Tensor")
def _run_opt_with_one_number(eps, clip_threshold, beta1, beta2, beta3, weight_decay, use_first_moment, learning_rate,
                             grad, param, exp_avg, exp_avg_sq_row, exp_avg_sq_col, sum_r, global_shape):
    """Apply CAME optimizer to the weight parameter using Tensor."""
    sum_grad_r, sum_grad_c, sum_grad_rc = P.ApplyCamePart1(grad, eps)
    exp_avg_sq_row_update, exp_avg_sq_col_update, update, sum_square_u = P.ApplyCamePart2(grad, sum_grad_r, sum_grad_c, sum_grad_rc, exp_avg_sq_row, exp_avg_sq_col, beta2, sum_r, global_shape)
    exp_avg_update, sum_u_r, sum_u_c, sum_u_rc = P.ApplyCamePart3(update, exp_avg, eps, beta1, clip_threshold, sum_square_u, global_shape, use_first_moment)
    param_update, exp_avg_sq_row_update, exp_avg_sq_col_update = P.ApplyCamePart4(param, exp_avg_update, exp_avg_sq_row_update, exp_avg_sq_col_update, weight_decay, learning_rate, beta3, sum_r, sum_u_r, sum_u_c, sum_u_rc, global_shape)

    F.assign(exp_avg_sq_row, F.cast(exp_avg_sq_row_update, F.dtype(exp_avg_sq_row)))
    F.assign(exp_avg_sq_col, F.cast(exp_avg_sq_col_update, F.dtype(exp_avg_sq_col)))
    F.assign(param, F.cast(param_update, F.dtype(param)))
    return True


class Came(Optimizer):
    r"""
    Implements CAME algorithm.

    .. math::
        \begin{aligned}
        \end{aligned}

    Args:

    Inputs:

    Raises:

    Supported Platforms:
        ``Ascend``

    Examples:

    """
    @opt_init_args_register
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999, 0.99), eps=1e-3, weight_decay=0.0, clip_threshold=1.0, use_first_moment=False, sum_r=None, global_shape=None):
        '''check args value and shape'''

        super(Came, self).__init__(lr, params, weight_decay)
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.beta3 = betas[2]
        self.eps=eps
        self.clip_threshold=clip_threshold
        self.use_first_moment=use_first_moment
        self.sum_r=sum_r
        self.global_shape=global_shape
        self.init_came_state()
        logging.info("Came init completed %s.", lr)

    def init_came_state(self):
        """init adafactor variables"""
        if self.beta1 > 0:
            self.use_first_moment = True
            self.exp_avg = self._parameters.clone(prefix="exp_avg", init='zeros')
        else:
            self.use_first_moment = False
            self.exp_avg = ParameterTuple([Parameter(Tensor(0.0))] * len(self._parameters))

        self.exp_avg_sq_row = []
        self.exp_avg_sq_col = []
        for param in self._parameters:
            param_dtype = param.dtype
            param_shape = param.shape
            param_name = param.name
            if len(param_shape) > 1:
                self.exp_avg_sq_row.append(Parameter(initializer(0, shape=param_shape[:-1], dtype=param_dtype),
                                                     name="exp_avg_sq_row_{}".format(param_name)))
                self.exp_avg_sq_col.append(Parameter(initializer(0, shape=param_shape[:-2] + param_shape[-1:],
                                                                 dtype=param_dtype),
                                                     name="exp_avg_sq_col_{}".format(param_name)))
            else:
                self.exp_avg_sq_row.append(Parameter(initializer(0, shape=(1,), dtype=param_dtype),
                                                     name="exp_avg_sq_row_{}".format(param_name)))
                self.exp_avg_sq_col.append(Parameter(initializer(0, shape=(1,), dtype=param_dtype),
                                                     name="exp_avg_sq_col_{}".format(param_name)))
        self.exp_avg_sq_row = ParameterTuple(self.exp_avg_sq_row)
        self.exp_avg_sq_col = ParameterTuple(self.exp_avg_sq_col)

    def construct(self, gradients, r, c):
        lr = self.get_lr()
        params = self._parameters()
        weight_decay = self.get_weight_decay()

        success = self.hyper_map()
        return success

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
from mindspore.common.api import jit
from mindspore.ops.operations import _inner_ops as P
from mindspore.ops import composite as C
from mindspore.ops import functional as F
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.common.tensor import Tensor
from mindspore import _checkparam as validator
from mindspore.nn.optim.optimizer import Optimizer
from mindspore.nn.optim.optimizer import opt_init_args_register

SHAPE_2D = 2
BETAS_LEN = 3
EPS_LEN = 2

_came_opt = C.MultitypeFuncGraph("came_opt")


@_came_opt.register("Tensor", "Float", "Float", "Float", "Float", "Tensor", "Bool", "Tensor", "Tensor", "Tensor",
                    "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor")
def _run_opt_with_one_number(eps, clip_threshold, beta1, beta2, beta3, weight_decay, use_first_moment, learning_rate,
                             sum_r, global_shape, grad, param, exp_avg, exp_avg_sq_row, exp_avg_sq_col,
                             exp_avg_insta_row, exp_avg_insta_col):
    """Apply CAME optimizer to the weight parameter using Tensor."""
    # Gradients only support 2d currently
    if len(grad.shape) != SHAPE_2D:
        raise ValueError(f"The shape of gradients must be 2d, shape(n, m), but got {len(grad.shape)}d.")

    op_applycamepart1 = P.ApplyCamePart1()
    op_applycamepart2 = P.ApplyCamePart2()
    op_applycamepart3 = P.ApplyCamePart3()
    op_applycamepart4 = P.ApplyCamePart4()
    sum_grad_r, sum_grad_c, sum_grad_rc = op_applycamepart1(grad, eps[0])
    exp_avg_sq_row_update, exp_avg_sq_col_update, update, sum_square_u = op_applycamepart2(grad, sum_grad_r, sum_grad_c,
                                                                                           sum_grad_rc, exp_avg_sq_row,
                                                                                           exp_avg_sq_col, beta2, sum_r,
                                                                                           global_shape)
    exp_avg_update, sum_u_r, sum_u_c, sum_u_rc = op_applycamepart3(update, exp_avg, eps[1], beta1, clip_threshold,
                                                                   sum_square_u, global_shape, use_first_moment)
    param_update, exp_avg_insta_row_update, exp_avg_insta_col_update = op_applycamepart4(param, exp_avg_update,
                                                                                         exp_avg_insta_row,
                                                                                         exp_avg_insta_col,
                                                                                         weight_decay, learning_rate,
                                                                                         beta3, sum_r, sum_u_r, sum_u_c,
                                                                                         sum_u_rc, global_shape)

    F.assign(exp_avg, F.cast(exp_avg_update, F.dtype(exp_avg)))
    F.assign(exp_avg_sq_row, F.cast(exp_avg_sq_row_update, F.dtype(exp_avg_sq_row)))
    F.assign(exp_avg_sq_col, F.cast(exp_avg_sq_col_update, F.dtype(exp_avg_sq_col)))
    F.assign(exp_avg_insta_row, F.cast(exp_avg_insta_row_update, F.dtype(exp_avg_insta_row)))
    F.assign(exp_avg_insta_col, F.cast(exp_avg_insta_col_update, F.dtype(exp_avg_insta_col)))
    F.assign(param, F.cast(param_update, F.dtype(param)))
    return True


def _check_param_value(learning_rate, betas, eps, weight_decay, clip_threshold, sum_r, global_shape, prim_name):
    """Check the type and shape of inputs."""
    # check learning_rate
    validator.check_value_type("lr", learning_rate, [float], prim_name)
    validator.check_non_negative_float(learning_rate, "lr", prim_name)
    # check betas
    validator.check_value_type("betas", betas, [tuple], prim_name)
    if len(betas) != BETAS_LEN:
        raise ValueError("betas must have 3 value: (beta1, beta2, beta3).")
    for i, ele in enumerate(betas):
        validator.check_value_type(f"betas{i}", ele, [float], prim_name)
        validator.check_float_range(ele, 0., 1., validator.INC_LEFT, f"betas{i}", prim_name)
    # check eps
    validator.check_value_type("eps", eps, [tuple], prim_name)
    if len(eps) != EPS_LEN:
        raise ValueError("eps must have 2 value: (eps1, eps2).")
    for i, ele in enumerate(eps):
        validator.check_value_type(f'eps{i}', ele, [float], prim_name)
        validator.check_positive_float(ele, "eps{i}", prim_name)
    # check other args
    validator.check_non_negative_float(weight_decay, "weight_decay", prim_name)
    validator.check_value_type("clip_threshold", clip_threshold, [float], prim_name)
    validator.check_positive_float(clip_threshold, "clip_threshold", prim_name)
    if sum_r is not None:
        if len(sum_r) != 1:
            raise ValueError(f"sum_r only support shape(1) if not None, but got shape({len(sum_r)}).")
        validator.check_value_type("sum_r", sum_r[0].item(), [float], prim_name)
    if global_shape is not None:
        if len(global_shape) != SHAPE_2D:
            raise ValueError(f"global_shape only support shape(2) if not None, but got shape{(len(global_shape))}.")
        validator.check_positive_int_sequence(global_shape, "global_shape", prim_name)


class Came(Optimizer):
    r"""
    Implements CAME algorithm.

    .. warning::
        This is an experimental API that is subject to change and/or deletion.

    .. math::
        \begin{aligned}
        \end{aligned}

    Args:
        - params (Union[list(Parameter), list(dict)]): list of parameters to optimize or dicts defining parameter groups
        - lr (float, optional): learning rate. Default: ``1e-3``.
        - betas (Tuple[float, float, float], optional): The exponential decay rate for the moment estimations.
          Its value should be in range [0.0, 1.0). Default: ``(0.9, 0.999, 0.99)``.
        - eps (Tuple[float, float], optional): The regularization constans for square gradient and parameter scale
          respectively. Its value must be greater than 0.. default: (1e-30, 1e-16).
        - weight_decay (float, optional): Weight decay (L2 penalty). Should be equal to or greater than 0. Default: 0.0.
        - clip_threshold (float, optional): The threshold of root mean square of final gradient update.
          Should be greater than 0. default: 1.0
        - sum_r (Tensor or None, optional): The sum_r tensor with data type must be in [float32].
          default: None. Input tensor of shape = 1D :math:`(1)`.
        - global_shape (Tuple[int64, int64] or None, optional) - The global_shape tuple with data type must be in
          [int64], and should be positive integer. Input tensor of shape = 1D :math:`(2)`.

    Inputs:
        - **gradients** (tuple[Tensor]) - The gradients of `params`. Input tensor of shape = 2D. :math:`(n, m)`.

    Raises:

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import nn
        >>> from mindspore.nn.optim.came import Came
        >>>
        >>> net = Net()
        >>> #1) Parameters use the default learning rate with None and weight decay with 0.
        >>> optim = Came(params=net.trainable_params())
        >>>
        >>> #2) Use parameter groups
        >>> all_params = net.trainable_params()
        >>> group_params = [{'params': [all_params[0]]}, {'params': [all_params[1]]}]
        >>> optim = Came(group_params, lr=0.1, weight_decay=0.0)
        >>> loss = nn.SoftmaxCrossEntropyWithLogits()
        >>> model = ms.Model(net, loss_fn=loss, optimizer=optim)
    """
    @opt_init_args_register
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999, 0.99), eps=(1e-30, 1e-16),
                 weight_decay=0.0, clip_threshold=1.0, sum_r=None, global_shape=None):
        '''check args value and shape'''
        _check_param_value(lr, betas, eps, weight_decay, clip_threshold, sum_r, global_shape, self.cls_name)

        super(Came, self).__init__(lr, params, weight_decay)
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.beta3 = betas[2]
        self.eps = eps
        self.clip_threshold = clip_threshold
        self.sum_r = sum_r
        self.global_shape = global_shape
        self.init_came_state()
        logging.info("Came init completed %s.", lr)

    def init_came_state(self):
        """init came variables"""
        if self.beta1 > 0:
            self.use_first_moment = True
            self.exp_avg = self._parameters.clone(prefix="exp_avg", init='zeros')
        else:
            self.use_first_moment = False
            self.exp_avg = ParameterTuple([Parameter(Tensor(0.0))] * len(self._parameters))

        self.exp_avg_sq_row = []
        self.exp_avg_sq_col = []
        self.exp_avg_insta_row = []
        self.exp_avg_insta_col = []
        for param in self._parameters:
            param_dtype = param.dtype
            param_shape = param.shape
            param_name = param.name
            if len(param_shape) > 1:
                self.exp_avg_sq_row.append(Parameter(initializer(0, shape=param_shape[:-1], dtype=param_dtype),
                                                     name=f"exp_avg_sq_row_{param_name}"))
                self.exp_avg_sq_col.append(Parameter(initializer(0, shape=param_shape[:-2] + param_shape[-1:],
                                                                 dtype=param_dtype),
                                                     name=f"exp_avg_sq_col_{param_name}"))
                self.exp_avg_insta_row.append(Parameter(initializer(0, shape=param_shape[:-1], dtype=param_dtype),
                                                        name=f"exp_avg_insta_row_{param_name}"))
                self.exp_avg_insta_col.append(Parameter(initializer(0, shape=param_shape[:-2] + param_shape[-1:],
                                                                    dtype=param_dtype),
                                                        name=f"exp_avg_insta_col_{param_name}"))
            else:
                self.exp_avg_sq_row.append(Parameter(initializer(0, shape=(1,), dtype=param_dtype),
                                                     name=f"exp_avg_sq_row_{param_name}"))
                self.exp_avg_sq_col.append(Parameter(initializer(0, shape=(1,), dtype=param_dtype),
                                                     name=f"exp_avg_sq_col_{param_name}"))
                self.exp_avg_insta_row.append(Parameter(initializer(0, shape=(1,), dtype=param_dtype),
                                                        name=f"exp_avg_insta_row_{param_name}"))
                self.exp_avg_insta_col.append(Parameter(initializer(0, shape=(1,), dtype=param_dtype),
                                                        name=f"exp_avg_insta_col_{param_name}"))
        self.exp_avg_sq_row = ParameterTuple(self.exp_avg_sq_row)
        self.exp_avg_sq_col = ParameterTuple(self.exp_avg_sq_col)
        self.exp_avg_insta_row = ParameterTuple(self.exp_avg_insta_row)
        self.exp_avg_insta_col = ParameterTuple(self.exp_avg_insta_col)

    @jit
    def construct(self, gradients):
        learning_rate = self.get_lr()
        weight_decay = self.get_weight_decay()

        success = self.hyper_map(F.partial(_came_opt, self.eps, self.clip_threshold, self.beta1, self.beta2, self.beta3,
                                           weight_decay, self.use_first_moment, learning_rate, self.sum_r,
                                           self.global_shape),
                                 gradients, self._parameters, self.exp_avg, self.exp_avg_sq_row, self.exp_avg_sq_col,
                                 self.exp_avg_insta_row, self.exp_avg_insta_col)
        return success

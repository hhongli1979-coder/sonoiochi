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
"""adafactor"""
import numpy as np
import mindspore.common.dtype as mstype
from mindspore import ops
from mindspore.common.tensor import Tensor
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.ops import functional as F, composite as C, operations as P
from mindspore._checkparam import Validator as validator
from mindspore._checkparam import Rel
from mindspore.nn.learning_rate_schedule import LearningRateSchedule
from mindspore.common.initializer import initializer
from .optimizer import Optimizer, opt_init_args_register

adafactor_opt = C.MultitypeFuncGraph("adafactor_opt")


@adafactor_opt.register("Bool", "Bool", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor",
                        "Tensor", "Tensor")
def _adafactor_opt_(use_first_moment, scale_parameter, eps1, eps2, clip_threshold, beta1, beta2, lr, gradient, param,
                    exp_avg_sq_v, exp_avg_sq):
    gradient_fp32 = F.cast(gradient, mstype.float32)
    param_fp32 = F.cast(param, mstype.float32)

    if scale_parameter:
        alpha = F.maximum(eps2, F.sqrt(F.reduce_mean(F.square(param_fp32)))) * lr
    else:
        alpha = lr

    grad_square = F.square(gradient_fp32) + eps1

    if F.rank(param_fp32) > 1:
        grad_square_row = F.reduce_mean(grad_square, -1)
        grad_square_col = F.reduce_mean(grad_square, -2)
        next_exp_avg_sq_v = beta2 * exp_avg_sq_v + (1 - beta2) * P.Concat(-1)((grad_square_row, grad_square_col))

        row_size = F.shape(grad_square)[-2]
        v = F.div(
            ops.matmul(
                F.expand_dims(next_exp_avg_sq_v[..., :row_size], -1),
                F.expand_dims(next_exp_avg_sq_v[..., row_size:], -2)
            ),
            F.expand_dims(P.ReduceMean(keep_dims=True)(next_exp_avg_sq_v[..., :row_size], -1), -1)
        )
    else:
        next_exp_avg_sq_v = beta2 * exp_avg_sq_v + (1 - beta2) * grad_square
        v = next_exp_avg_sq_v

    F.assign(exp_avg_sq_v, next_exp_avg_sq_v)
    u = gradient_fp32 / F.maximum(F.sqrt(v), 1e-30)
    u /= F.maximum(
        1,
        F.sqrt(F.reduce_mean(F.square(u))) / clip_threshold,
    )

    if use_first_moment:
        next_exp_avg_sq = beta1 * exp_avg_sq + (1 - beta1) * u
        F.assign(exp_avg_sq, next_exp_avg_sq)
        u = next_exp_avg_sq

    param_fp32 -= alpha * u

    return F.assign(param, F.cast(param_fp32, F.dtype(param)))


class _AdafactorLR_(LearningRateSchedule):
    def __init__(self, warmup_init=False):
        super(_AdafactorLR_, self).__init__()
        validator.check_value_type("warmup_init", warmup_init, [bool], self.cls_name)
        self.warmup_init = warmup_init

    def construct(self, global_step):
        if self.warmup_init:
            min_step = 1e-6 * global_step
        else:
            min_step = 1e-2
        return F.minimum(min_step, F.pows(global_step, -0.5))


class Adafactor(Optimizer):
    r"""
    Updates gradients by the Adaptive Learning Rates with Sublinear Memory Cost (Adafactor) algorithm.

    The Adafactor algorithm is proposed in `Adafactor: Adafactor: Adaptive Learning Rates with Sublinear Memory Cost <https://arxiv.org/abs/1804.04235>`_.

    Adafactor for weight vector are as follows,

    .. math::
        \begin{array}{l} \\
        \alpha_{t}=\max \left(\epsilon_{2}, \operatorname{RMS}\left(X_{t-1}\right)\right) \rho_{t} \\
        G_{t}=\nabla f_{t}\left(X_{t-1}\right) \\
        \hat{V}_{t}=\hat{\beta}_{2} \hat{V}_{t-1}+\left(1-\hat{\beta}_{2_{t}}\right)\left(G_{t}^{2}+\epsilon_{1} 1_{n}\right) \\
        U_{t}=G_{t} / \sqrt{\hat{V}_{t}} \\
        \hat{U}_{t}=U_{t} / \max \left(1, \operatorname{RMS}\left(U_{t}\right) / d\right) \\
        X_{t}=X_{t-1}-\alpha_{t} \hat{U}_{t}
        \end{array}

    Adafactor for weight matrices are as follows,

    .. math::
        \begin{array}{l} \\
        \alpha_{t}=\max \left(\epsilon_{2}, \operatorname{RMS}\left(X_{t-1}\right)\right) \rho_{t} \\
        G_{t}=\nabla f_{t}\left(X_{t-1}\right) \\
        R_{t}=\hat{\beta}_{2 t} R_{t-1}+\left(1-\hat{\beta}_{2 t}\right)\left(G_{t}^{2}+\epsilon_{1} 1_{n} 1_{m}^{\top}\right) 1_{m} \\
        C_{t}=\hat{\beta}_{2 t} C_{t-1}+\left(1-\hat{\beta}_{2 t}\right) 1_{n}^{\top}\left(G_{t}^{2}+\epsilon_{1} 1_{n} 1_{m}^{\top}\right) \\
        \hat{V}_{t}=R_{t} C_{t} / 1_{n}^{\top} R_{t} \\
        U_{t}=G_{t} / \sqrt{\hat{V}_{t}} \\
        \hat{U}_{t}=U_{t} / \max \left(1, \operatorname{RMS}\left(U_{t}\right) / d\right) \\
        X_{t}=X_{t-1}-\alpha_{t} U_{t}
        \end{array}

    Where RMS is:

    .. math::
        \operatorname{RMS}\left(U_{t}\right)=\operatorname{RMS}_{x \in X}\left(u_{x t}\right)= \\
        \sqrt{\operatorname{Mean}_{x \in X}\left(\frac{\left(g_{x t}\right)^{2}}{\hat{v}_{x t}}\right)}

    :math:`x` is each individual parameter,
    :math:`t` is assumed to be the current number of steps,
    :math:`a_{t}` is the learning rate,
    :math:`f(X)` is the loss function,
    :math:`\epsilon1` and :math:`\epsilon2` is a small positive number to prevent errors,
    :math:`d` is the clipping threshold,
    :math:`\beta_{2}` is the moment decay,
    :math:`\rho` is the relative step size,
    :math:`R` is the running averages of the row sums of the squared gradient,
    :math:`C` is the running averages of the column sums of the squared gradient.

    Note:
        The learning rate depending of this optimizer will be control by the *scale_parameter*, *relative_step* and
        *warmup_init* options. To use a manual (external) learning rate schedule, it shoule be set `scale_parameter=False`
        and `relative_step=False`.

        If parameters is not used in the network, please do not add it to the optimizer,
        otherwise the calculation result will be abnormal.

        When separating parameter groups, the weight decay in each group will be applied on the parameters if the
        weight decay is positive. When not separating parameter groups, the `weight_decay` in the API will be applied
        on the parameters without 'beta' or 'gamma' in their names if `weight_decay` is positive.

        When separating parameter groups, if you want to centralize the gradient, set grad_centralization to True,
        but the gradient centralization can only be applied to the parameters of the convolution layer.
        If the parameters of the non convolution layer are set to True, an error will be reported.

        To improve parameter groups performance, the customized order of parameters is supported.

        The sparse strategy is applied while the SparseGatherV2 operator is used for forward network.
        The sparse feature is under continuous development. If the sparse strategy wants to be executed on the host,
        set the target to the CPU.


    Args:
        params (Union[list[Parameter], list[dict]]): When the `params` is a list of `Parameter` which will be updated,
            the element in `params` must be class `Parameter`.

        learning_rate (Union[float, Tensor]): A value or a graph for the learning rate.
            When the learning_rate is a Tensor in a 1D dimension.
            If the type of `learning_rate` is int, it will be converted to float. Default: None.
        eps (float): The regularization constans for square gradient and parameter scale respectively.
            default: (1e-30, 1e-3)
        clip_threshold (Union[float, Tensor]): The threshold of root mean square of final gradient update. default: 1.0
        decay_rate (Union[float, Tensor]): The coefficient used to compute running averages of square gradient.
            default: -0.8
        beta1 (float): The coefficient to computing running averages of gradient. Should be in range (0.0, 1.0).
               Default: None.
        weight_decay (float): Weight decay (L2 penalty). It must be equal to or greater than 0. Default: 0.0.
        scale_parameter (bool): If True, learning rate is scaled by root mean square of parameter. default: True
        relative_step (bool): If True, time-dependent learning rate is computed instead of external learning rate.
            default: True
        warmup_init (bool): The time-dependent learning rate computation depends on whether warm-up
            initialization is being used. default: False
        compression (bool): If True, the data type of exp_avg will be compression to float16
        loss_scale (float): A floating point value for the loss scale. Should be greater than 0. In general, use the
            default value. Only when `FixedLossScaleManager` is used for training and the `drop_overflow_update` in
            `FixedLossScaleManager` is set to False, then this value needs to be the same as the `loss_scale` in
            `FixedLossScaleManager`. Refer to class :class:`mindspore.FixedLossScaleManager` for more details.
            Default: 1.0.

    Inputs:
        - **gradients** (tuple[Tensor]) - The gradients of `params`, the shape is the same as `params`.

    Outputs:
        Tensor[bool], the value is True.

    Raises:
        TypeError: If `learning_rate` is not one of int, float, Tensor, Iterable, LearningRateSchedule.
        TypeError: If element of `parameters` is neither Parameter nor dict.
        TypeError: If `beta1`, `beta2`, `eps` or `loss_scale` is not a float.
        TypeError: If `weight_decay` is neither float nor int.
        TypeError: If `use_locking` or `use_nesterov` is not a bool.
        ValueError: If `loss_scale` or `eps` is less than or equal to 0.
        ValueError: If `beta1`, `beta2` is not in range (0.0, 1.0).
        ValueError: If `weight_decay` is less than 0.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> net = Net()
        >>> #1) All parameters use the same learning rate and weight decay
        >>> optim = nn.Adafactor(params=net.trainable_params())
        >>>
        >>> #2) Use parameter groups and set different values
        >>> conv_params = list(filter(lambda x: 'conv' in x.name, net.trainable_params()))
        >>> no_conv_params = list(filter(lambda x: 'conv' not in x.name, net.trainable_params()))
        >>> group_params = [{'params': conv_params, 'weight_decay': 0.01, 'grad_centralization':True},
        ...                 {'params': no_conv_params, 'lr': 0.01},
        ...                 {'order_params': net.trainable_params()}]
        >>> optim = nn.Adafactor(group_params, learning_rate=0.1, weight_decay=0.0)
        >>> # The conv_params's parameters will use default learning rate of 0.1 and weight decay of 0.01 and grad
        >>> # centralization of True.
        >>> # The no_conv_params's parameters will use learning rate of 0.01 and default weight decay of 0.0 and grad
        >>> # centralization of False.
        >>> # The final parameters order in which the optimizer will be followed is the value of 'order_params'.
        >>>
        >>> loss = nn.SoftmaxCrossEntropyWithLogits()
        >>> model = Model(net, loss_fn=loss, optimizer=optim)
    """
    @opt_init_args_register
    def __init__(self,
                 params,
                 learning_rate=None,
                 eps=(1e-30, 1e-3),
                 clip_threshold=1.0,
                 decay_rate=0.8,
                 beta1=None,
                 weight_decay=0.0,
                 scale_parameter=True,
                 relative_step=True,
                 warmup_init=False,
                 compression=False,
                 loss_scale=1.0):
        if learning_rate is not None and relative_step:
            raise ValueError("Cannot combine manual lr and relative_step options", learning_rate)
        if warmup_init and not relative_step:
            raise ValueError("warmup_init requires relative_step=True")
        if learning_rate is None and not relative_step:
            raise ValueError("Cannot learning_rate is None and relative_step=False")
        validator.check_value_type("warmup_init", warmup_init, [bool], self.cls_name)
        if learning_rate is None:
            learning_rate = _AdafactorLR_(warmup_init)
        else:
            raise NotImplementedError("Not Support for manual learning rate schedule")

        if beta1 == None:
            beta1 = 0.0

        super(Adafactor, self).__init__(learning_rate, params, weight_decay, loss_scale)
        validator.check_value_type("eps", eps, [list, tuple], self.cls_name)

        if len(eps) != 2:
            raise ValueError("eps must have 2 value：(eps1, eps2).")
        for i, ele in enumerate(eps):
            validator.check_value_type("eps{}".format(i), ele, [float], self.cls_name)
            validator.check_non_negative_float(ele, "eps{}".format(i), self.cls_name)
        validator.check_value_type("clip_threshold", clip_threshold, [float], self.cls_name)
        validator.check_non_negative_float(clip_threshold, "clip_threshold", self.cls_name)
        validator.check_value_type("decay_rate", decay_rate, [float], self.cls_name)
        validator.check_float_range(decay_rate, 0, 1, Rel.INC_NEITHER, "decay_rate", self.cls_name)
        validator.check_value_type("scale_parameter", scale_parameter, [bool], self.cls_name)
        validator.check_value_type("relative_step", relative_step, [bool], self.cls_name)
        validator.check_value_type("compression", compression, [bool], self.cls_name)
        validator.check_value_type("beta1", beta1, [int, float], self.cls_name)
        validator.check_non_negative_float(float(beta1), "beta1", self.cls_name)

        self.eps1 = Tensor(eps[0], dtype=mstype.float32).reshape(-1)
        self.eps2 = Tensor(eps[1], dtype=mstype.float32).reshape(-1)
        self.clip_threshold = Tensor(clip_threshold, dtype=mstype.float32).reshape(-1)
        self.decay_rate = Tensor(decay_rate, dtype=mstype.float32).reshape(-1)
        self.scale_parameter = scale_parameter
        self.beta1 = Tensor(beta1, dtype=mstype.float32).reshape(-1)
        self.warmup_init = warmup_init
        self.relative_step = relative_step
        self.compression = compression

        if beta1 > 0:
            self.exp_avg_sq = self.parameters.clone(prefix="exp_avg_sq", init='zeros')
            self.use_first_moment = True
        else:
            self.exp_avg_sq = ParameterTuple([Parameter(Tensor(0.0))] * len(self.parameters))
            self.use_first_moment = False

        exp_avg_sq_v = []
        for weight in self.parameters:
            shape = list(weight.shape)
            if len(shape) >= 2:
                rc = Tensor(np.zeros((shape[:-2] + [shape[-1] + shape[-2]])), dtype=mstype.float32)
                exp_avg_sq_v.append(Parameter(rc, name="exp_avg_sq_rc." + weight.name))
            else:
                vv = Tensor(np.zeros(shape), dtype=mstype.float32)
                exp_avg_sq_v.append(Parameter(vv, name="exp_avg_sq_vv." + weight.name))

        self.exp_avg_sq_v = ParameterTuple(exp_avg_sq_v)

        if not self.dynamic_lr:
            self.global_step = Parameter(initializer(0, [1]), name='global_step')

    def construct(self, gradients):
        params = self.parameters
        gradients = self.decay_weight(gradients)
        gradients = self.gradients_centralization(gradients)
        gradients = self.scale_grad(gradients)

        lr = self.get_lr()
        step = self.global_step
        beta2 = 1 - F.pows(step, -self.decay_rate)

        if self.is_group_lr:
            optim_result = self.hyper_map(
                F.partial(adafactor_opt, self.use_first_moment, self.scale_parameter, self.eps1, self.eps2,
                          self.clip_threshold, self.beta1, beta2),
                lr, gradients, params, self.exp_avg_sq_v, self.exp_avg_sq)
        else:
            optim_result = self.hyper_map(
                F.partial(adafactor_opt, self.use_first_moment, self.scale_parameter, self.eps1, self.eps2,
                          self.clip_threshold, self.beta1, beta2, lr),
                gradients, params, self.exp_avg_sq_v, self.exp_avg_sq)

        if not self.dynamic_lr:
            optim_result = F.depend(optim_result, F.assign_add(self.global_step, 1))

        return optim_result



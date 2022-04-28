# Copyright 2020-2022 Huawei Technologies Co., Ltd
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
"""momentum"""
from mindspore.ops import functional as F, composite as C, operations as P
from mindspore.common.parameter import Parameter
from mindspore.common.tensor import Tensor
import mindspore.common.dtype as mstype
from mindspore._checkparam import Validator
from .optimizer import Optimizer
from .optimizer import opt_init_args_register

_momentum_opt = C.MultitypeFuncGraph("keras_momentum_opt")


@_momentum_opt.register("Function", "Tensor", "Tensor", "Tensor", "Tensor", "Tensor")
def _tensor_run_opt(opt, momentum, learning_rate, gradient, weight, accum):
    success = True
    success = F.depend(success, opt(weight, accum, learning_rate, gradient, momentum))
    return success


class KerasMomentum(Optimizer):
    r"""
    Update `var` according to the momentum scheme.

    .. math::
     \begin{array}{ll} \\
         accum = accum * momentum - grad * lr \\
         var =
         \begin{cases}
             var + accum * momentum - grad * lr, &\text{if use_nesterov} \\
             var + accum, &\text{else}
         \end{cases}
     \end{array}

    Refer to the paper `On the importance of initialization and momentum in deep
    learning <https://dl.acm.org/doi/10.5555/3042817.3043064>`_  for more details.

    Inputs of `var`, `accum` and `grad` comply with the implicit type conversion rules
    to make the data types consistent.
    If they have different data types, the lower priority data type will be converted to
    relatively highest priority data type.
    RuntimeError exception will be thrown when the data type conversion of Parameter is required.

    Args:
     use_locking (bool): If `True`, updating of the `var` and `accum` tensors will be protected by a lock;
                         Otherwise the behavior is undefined, but may exhibit less contention. Default: False.
     use_nesterov (bool): If `True`, the tensor passed to compute grad will be var + momentum * accum,
                         so in the end, the var you get is actually var + momentum * accum. Default: False.

    Inputs:
     - **var** (Parameter) - Variable to be updated. With float16 or float32 data type.
     - **accum** (Parameter) - Must have the same shape and type as `var`. With float16 or float32 data type.
     - **lr** (Union[Number, Tensor]) - Scaling factor. Must be a scalar. With float16 or float32 data type.
     - **grad** (Tensor) - The gradient. Must have the same shape and type as `var`.
       With float16 or float32 data type.
     - **momentum** (Union[Number, Tensor]) - Momentum. Must be a scalar. With float16 or float32 data type.

    Outputs:
     Tuple of 2 Tensors, the updated parameters.

     - **var** (Tensor) - The same shape and data type as `var`.
     - **accum** (Tensor) - The same shape and data type as `accum`.

    Raises:
     TypeError: If the use_locking or use_nesterov is not a bool.
     TypeError: If `var` or `accum` is not a Parameter.
     TypeError: If `lr` is neither a Number nor a Tensor.
     TypeError: If `grad` is not a Tensor.
     TypeError: If `momentum` is neither a Number nor a Tensor.
     TypeError: If dtype of `var`, `accum`, `lr`, `grad`, `momentum` is neither float16 nor float32.
     ValueError: If `accum` or `grad` doesn't have the same shape as `var`.
     ValueError: If the shape size of `lr`, `momentum` is not 0.

    Supported Platforms:
     ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import nn, Model
        >>>
        >>> net = Net()
        >>> #1) All parameters use the same learning rate and weight decay
        >>> optim = nn.KerasMomentum(params=net.trainable_params(), learning_rate=0.1, momentum=0.9)
        >>>
        >>> #2) Use parameter groups and set different values
        >>> conv_params = list(filter(lambda x: 'conv' in x.name, net.trainable_params()))
        >>> no_conv_params = list(filter(lambda x: 'conv' not in x.name, net.trainable_params()))
        >>> group_params = [{'params': conv_params, 'weight_decay': 0.01, 'grad_centralization':True},
        ...                 {'params': no_conv_params, 'lr': 0.01},
        ...                 {'order_params': net.trainable_params()}]
        >>> optim = nn.KerasMomentum(group_params, learning_rate=0.1, momentum=0.9, weight_decay=0.0)
        >>> # The conv_params's parameters will use a learning rate of default value 0.1 and a weight decay of 0.01 and
        >>> # grad centralization of True.
        >>> # The no_conv_params's parameters will use a learning rate of 0.01 and a weight decay of default value 0.0
        >>> # and grad centralization of False..
        >>> # The final parameters order in which the optimizer will be followed is the value of 'order_params'.
        >>>
        >>> loss = nn.SoftmaxCrossEntropyWithLogits()
        >>> model = Model(net, loss_fn=loss, optimizer=optim, metrics=None)
    """

    @opt_init_args_register
    def __init__(self, params, learning_rate, momentum, weight_decay=0.0, loss_scale=1.0, use_nesterov=False):
        super(KerasMomentum, self).__init__(learning_rate, params, weight_decay, loss_scale)
        Validator.check_value_type("momentum", momentum, [float], self.cls_name)
        if isinstance(momentum, float) and momentum < 0.0:
            raise ValueError("For 'Momentum', the argument 'momentum' should be at least 0.0, "
                             "but got {}".format(momentum))
        self.momentum = Parameter(Tensor(momentum, mstype.float32), name="momentum")
        self.params = self.parameters
        self.use_nesterov = Validator.check_bool(use_nesterov)
        self.accum = self.params.clone(prefix="accum", init='zeros')
        self.opt = P.ApplyKerasMomentum(use_nesterov=self.use_nesterov)

    def construct(self, gradients):
        params = self.params
        accum = self.accum
        gradients = self.decay_weight(gradients)
        gradients = self.gradients_centralization(gradients)
        gradients = self.scale_grad(gradients)
        lr = self.get_lr()
        if self.is_group_lr:
            success = self.hyper_map(F.partial(_momentum_opt, self.opt, self.momentum),
                                     lr, gradients, params, accum)
        else:
            success = self.hyper_map(F.partial(_momentum_opt, self.opt, self.momentum, lr),
                                     gradients, params, accum)
        return success

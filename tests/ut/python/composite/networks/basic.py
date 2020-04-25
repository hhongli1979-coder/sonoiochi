import logging
import numpy as np
from typing import Iterable

import mindspore.common.dtype as mstype
from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore._checkparam import check_int_positive, check_bool
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops import composite as C
from mindspore.nn.optim.optimizer import Optimizer
from mindspore.common.parameter import Parameter, ParameterTuple
from mindspore.common.initializer import initializer
from mindspore._checkparam import ParamValidator as validator
from mindspore._checkparam import Rel
from mindspore.nn.composite_ops import BiasAdd
from mindspore.nn.composite_ops import ApplyMomentum
from mindspore.nn.composite_ops import FusedBatchNorm
from mindspore.nn.composite_ops import BNTrainingUpdate, BNTrainingUpdateX, BNTrainingUpdateSum, BNTrainingUpdateGrad
from mindspore.nn.composite_ops import BNTrainingReduceGrad
from mindspore.ops.composite.multitype_ops.zeros_like_impl import zeros_like

class FusedBatchNorm_4(Cell):
    def __init__(self):
        super(FusedBatchNorm_4, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode = 1)
        self.bn_training_reduce_grad = BNTrainingReduceGrad()
        self.bn_training_update = BNTrainingUpdate()

    def construct(self, x, scale, b, mean, variance):
        sum_, square_sum_ = self.bn_training_reduce(x)
        ret = self.bn_training_update(x, sum_, square_sum_, scale, b, mean, variance)
        return ret

    def bprop(self, x, scale, b, mean, variance, out, dout):
        saved_mean = out[1]
        saved_variance = out[2]
        diff_scale, diff_offset = BNTrainingUpdateGrad()(dout[0], x, saved_mean, saved_variance)
        y = self.bn_training_reduce_grad(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)


class FusedBatchNorm_3(Cell):
    def __init__(self):
        super(FusedBatchNorm_3, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode = 1)
        self.bn_training_update_sum = BNTrainingUpdateSum()
        self.bn_training_update_x = BNTrainingUpdateX()

    def construct(self, x, scale, b, mean, variance):
        sum_, square_sum_ = self.bn_training_reduce(x)
        multiplier, addend, save_mean_reduce, save_variance_reduce = \
            self.bn_training_update_sum(x, sum_, square_sum_, scale, b, mean, variance)
        ret = self.bn_training_update_x(x, multiplier, addend)
        return ret, save_mean_reduce, save_variance_reduce

    def bprop(self, x, scale, b, mean, variance, out, dout):
        saved_mean = out[1]
        saved_variance = out[2]
        diff_scale, diff_offset = BNTrainingUpdateGrad()(dout[0], x, saved_mean, saved_variance)
        y = P._grad_ops.BNTrainingReduceGrad()(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)

class FusedBatchNorm_2(Cell):
    def __init__(self):
        super(FusedBatchNorm_2, self).__init__()
        self.bn_training_reduce = P.nn_ops.BNTrainingReduce(mode = 1)
        self.bn_training_update = BNTrainingUpdate()

    def construct(self, x, scale, b, mean, variance):
        sum_, square_sum_ = self.bn_training_reduce(x)
        ret = self.bn_training_update(x, sum_, square_sum_, scale, b, mean, variance)
        return ret

    def bprop(self, x, scale, b, mean, variance, out, dout):
        saved_mean = out[1]
        saved_variance = out[2]
        diff_scale, diff_offset = BNTrainingUpdateGrad()(dout[0], x, saved_mean, saved_variance)
        y = P._grad_ops.BNTrainingReduceGrad()(dout[0], x, diff_scale, diff_offset, scale, saved_mean, saved_variance)
        return y, diff_scale, diff_offset, zeros_like(mean), zeros_like(variance)

'''
using FusedBatchNorm2 which divided BatchNorm
'''
class BatchNorm2d_2(Cell):
    """Batch normalization layer over a 4D input."""
    def __init__(self,
                 num_features,
                 eps=1e-5,
                 momentum=0.9,
                 affine=True,
                 gamma_init='ones',
                 beta_init='zeros',
                 moving_mean_init='zeros',
                 moving_var_init='ones',
                 use_batch_statistics=True):
        super(BatchNorm2d_2, self).__init__()
        if num_features < 1:
            raise ValueError("num_features must be at least 1")

        if momentum < 0 or momentum > 1:
            raise ValueError("momentum should be a number in range [0, 1], but got {}".format(momentum))

        self.use_batch_statistics = use_batch_statistics
        self.num_features = num_features
        self.eps = eps
        self.moving_mean = Parameter(initializer(
            moving_mean_init, num_features), name="mean", requires_grad=False)
        self.moving_variance = Parameter(initializer(
            moving_var_init, num_features), name="variance", requires_grad=False)
        self.gamma = Parameter(initializer(
            gamma_init, num_features), name="gamma", requires_grad=affine)
        self.beta = Parameter(initializer(
            beta_init, num_features), name="beta", requires_grad=affine)

        self.momentum = momentum
        self.bn_train = FusedBatchNorm_3()
        self.bn_infer = P.BatchNorm(is_training=False, epsilon=self.eps)

    def _check_data_dim(self, x):
        raise NotImplementedError

    def construct(self, x):
        if self.training and self.use_batch_statistics:
            y, _, _ = self.bn_train(x,
                                    self.gamma,
                                    self.beta,
                                    self.moving_mean,
                                    self.moving_variance)
        else:
            y = self.bn_infer(x,
                              self.gamma,
                              self.beta,
                              self.moving_mean,
                              self.moving_variance)
        return y

    def extend_repr(self):
        return 'num_features={}, eps={}, momentum={}, gamma={}, beta={}, moving_mean={}, moving_variance={}'.format(
            self.num_features, self.eps, self.momentum, self.gamma, self.beta, self.moving_mean, self.moving_variance)

class Dense(Cell):
    r"""
    Functional interface for the densely-connected layer.

    This layer implements the operation as:
    :math:`\text{outputs} = \text{activation}(\text{inputs} * \text{kernel} + \text{bias})`.

    The activation is the activation function passed as the activation
    argument (if not None), kernel is a weights matrix with the same data type as the
    inputs created by the layer, and bias is a bias vector with the same data type
    as the inputs created by the layer (only if has_bias is True).

    Args:
        in_channels (int): The dimension of the input space.
        out_channels (int): The dimension of the output space.
        weight_init (Tensor): The dtype is same as input x. The trainable weight_init parameter. Default: "normal".
        bias_init (Tensor): The dtype is same as input x. The trainable bias_init parameter. Default: "zeros".
        has_bias (bool): Specifies whether the layer uses a bias vector. Default: True.
        activation (str): Regularizer function applied to the output of the layer,
                    eg. 'relu'. Default: ''.

    Returns:
        Tensor, output tensor.

    Inputs:
        - **input** (Tensor) - Tensor of shape :math:`(N, C_{in})`.

    Outputs:
        Tensor of shape :math:`(N, C_{out})`.

    Raises:
        ValueError: If weight_init or bias_init shape is incorrect.

    Examples:
        >>> net = Dense(64, 8)
        >>> input = Tensor(np.random.randint(0, 255, [128, 64]), mstype.float32)
        >>> net(input)
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 weight_init='normal',
                 bias_init='zeros',
                 has_bias=True,
                 activation=None):
        super(Dense, self).__init__()
        self.in_channels = check_int_positive(in_channels)
        self.out_channels = check_int_positive(out_channels)
        self.has_bias = check_bool(has_bias)

        if isinstance(weight_init, Tensor):
            if weight_init.dim() != 2 or weight_init.shape()[0] != out_channels or \
               weight_init.shape()[1] != in_channels:
                raise ValueError("weight_init shape error")

        self.weight = Parameter(initializer(weight_init, [out_channels, in_channels]), name="weight")

        if self.has_bias:
            if isinstance(bias_init, Tensor):
                if bias_init.dim() != 1 or bias_init.shape()[0] != out_channels:
                    raise ValueError("bias_init shape error")

        self.bias = Parameter(initializer(bias_init, [out_channels]), name="bias")

        self.matmul = P.MatMul(transpose_b=True)
        # self.bias_add = P.BiasAdd()
        self.bias_add = BiasAdd()

        # self.activation = get_activation(activation)
        self.activation = None
        self.activation_flag = self.activation is not None

    def construct(self, x):
        """Use operators to construct to Dense layer."""
        output = self.bias_add(self.matmul(x, self.weight), self.bias)

        # if self.has_bias:
        # else:
        #     output = self.matmul(x, self.weight)

        if self.activation_flag:
            return self.activation(output)
        return output

    def extend_repr(self):
        """A pretty print for Dense layer."""
        str_info = 'in_channels={}, out_channels={}, weight={}, has_bias={}' \
                   .format(self.in_channels, self.out_channels, self.weight, self.has_bias)
        if self.has_bias:
            str_info = str_info + ', bias={}'.format(self.bias)

        if self.activation_flag:
            str_info = str_info + ', activation={}'.format(self.activation)

        return str_info


class BatchNorm2d(Cell):
    """Batch normalization layer over a 4D input."""
    def __init__(self,
                 num_features,
                 eps=1e-5,
                 momentum=0.9,
                 affine=True,
                 gamma_init='ones',
                 beta_init='zeros',
                 moving_mean_init='zeros',
                 moving_var_init='ones',
                 use_batch_statistics=True):
        super(BatchNorm2d, self).__init__()
        if num_features < 1:
            raise ValueError("num_features must be at least 1")

        if momentum < 0 or momentum > 1:
            raise ValueError("momentum should be a number in range [0, 1], but got {}".format(momentum))

        self.use_batch_statistics = use_batch_statistics
        self.num_features = num_features
        self.eps = eps
        self.moving_mean = Parameter(initializer(
            moving_mean_init, num_features), name="mean", requires_grad=False)
        self.moving_variance = Parameter(initializer(
            moving_var_init, num_features), name="variance", requires_grad=False)
        self.gamma = Parameter(initializer(
            gamma_init, num_features), name="gamma", requires_grad=affine)
        self.beta = Parameter(initializer(
            beta_init, num_features), name="beta", requires_grad=affine)

        self.momentum = momentum
        self.bn_train = FusedBatchNorm(mode=1,
                                       epsilon=self.eps,
                                       momentum=self.momentum)
        self.bn_infer = P.BatchNorm(is_training=False, epsilon=self.eps)

    def _check_data_dim(self, x):
        raise NotImplementedError

    def construct(self, x):
        if self.training and self.use_batch_statistics:
            y = self.bn_train(x,
                              self.gamma,
                              self.beta,
                              self.moving_mean,
                              self.moving_variance)
        else:
            y = self.bn_infer(x,
                              self.gamma,
                              self.beta,
                              self.moving_mean,
                              self.moving_variance)
        return y

    def extend_repr(self):
        return 'num_features={}, eps={}, momentum={}, gamma={}, beta={}, moving_mean={}, moving_variance={}'.format(
            self.num_features, self.eps, self.momentum, self.gamma, self.beta, self.moving_mean, self.moving_variance)

run_opt = C.MultitypeFuncGraph("run_opt")

apply_decay = C.MultitypeFuncGraph("apply_decay")

grad_scale = C.MultitypeFuncGraph("grad_scale")

op_add = P.AddN()

@run_opt.register("Function", "Number", "Number", "Tensor", "Tensor", "Tensor")
def _tensor_run_opt(opt, learning_rate, momentum, gradient, weight, moment):
    """Apply momentum optimizer to the weight parameter."""
    success = True
    fake_output = opt(weight, moment, gradient)
    success = F.depend(success, fake_output)
    return success

@apply_decay.register("Number", "Bool", "Tensor", "Tensor")
def tensor_apply_decay(weight_decay, if_apply, weight, gradient):
    """Get grad with weight_decay."""
    if if_apply:
        return op_add((gradient, weight * F.scalar_to_array(weight_decay)))
    return gradient

@grad_scale.register("Number", "Tensor")
def tensor_grad_scale(scale, grad):
    """Get grad with scale."""
    if scale == 1.0:
        return grad
    cast_op = P.Cast()
    type_op = P.DType()
    return grad * cast_op(F.scalar_to_array(scale), type_op(grad))

class Momentum(Optimizer):
    """
    Optimizer that implements the Momentum algorithm.

    Refer to On paper the importance of initialization and momentum in deep learning for more details.

    Args:
        params (list): Parameters to be updated.
        learning_rate (Union[float, Tensor, Iterable]): A value for the learning rate. When the learning_rate is
                                                        Iterable or a Tensor and the dims of the Tensor is 1,
                                                        use dynamic learning rate, then the i-th step will
                                                        take the i-th value as the learning rate.
                                                        When the learning_rate is float or learning_rate is a Tensor
                                                        but the dims of the Tensor is 0, use fixed learning rate.
                                                        Other cases are not supported.
        momentum (float): A floating hyperparameter of the momentum, means momentum for the moving average.
        weight_decay (float): Weight decay (L2 penalty). Default: 0.0.
        loss_scale (float): A floating point value for the loss scale. Default: 1.0.
        decay_filter (Function): A function to determine whether apply weight decay on parameters. Default:
                                 lambda x: 'beta' not in x.name and 'gamma' not in x.name.

    Raises:
        ValueError: If the momentum is less than 0.0.
    """

    def __init__(self, params, learning_rate, momentum, weight_decay=0.0, loss_scale=1.0,
                 decay_filter=lambda x: 'beta' not in x.name and 'gamma' not in x.name):

        super(Momentum, self).__init__(learning_rate, params)
        if isinstance(momentum, float) and momentum < 0.0:
            raise ValueError("momentum should be at least 0.0, but got momentum {}".format(momentum))
        if isinstance(learning_rate, Iterable) or \
                (isinstance(learning_rate, Tensor) and learning_rate.dim() == 1):
            self.dynamic_lr = True
            self.gather = P.GatherV2()
            self.assignadd = P.AssignAdd()
            self.global_step = Parameter(initializer(0, [1], mstype.int32), name="global_step")
            self.axis = 0
        else:
            self.dynamic_lr = False
            self.gather = None
            self.assignadd = None
            self.global_step = None
            self.axis = None
        self.momentum = Parameter(momentum, name="momentum")
        self.params = self.parameters
        self.moments = self.params.clone(prefix="moments", init='zeros')
        self.decay_tf = tuple(decay_filter(x) for x in self.parameters)
        self.hyper_map = C.HyperMap()
        self.opt = ApplyMomentum(learning_rate, momentum)
        self.weight_decay = weight_decay * loss_scale
        self.reciprocal_scale = 1.0 / loss_scale
        self.one = Tensor(1, mstype.int32)

    def construct(self, grads):
        params = self.params
        moments = self.moments
        if self.weight_decay > 0:
            grads = self.hyper_map(F.partial(apply_decay, self.weight_decay), self.decay_tf, params, grads)
        if self.reciprocal_scale != 1.0:
            grads = self.hyper_map(F.partial(grad_scale, self.reciprocal_scale), grads)
        if self.dynamic_lr:
            lr = self.gather(self.learning_rate, self.global_step, self.axis)
            F.control_depend(lr, self.assignadd(self.global_step, self.one))
        else:
            lr = self.learning_rate
        success = self.hyper_map(F.partial(run_opt, self.opt, lr, self.momentum), grads, params, moments)
        return success

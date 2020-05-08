import logging
import numpy as np

from mindspore.common.tensor import Tensor
from mindspore.nn import Cell
from mindspore._checkparam import check_int_positive, check_bool
from mindspore.ops import operations as P
from mindspore.ops import composite as C
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore._checkparam import Rel
from mindspore.ops.operations import rops as RO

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
        self.bn_train = RO.FusedBatchNorm(mode=1,
                                          epsilon=self.eps,
                                          momentum=self.momentum)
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
        self.bias_add = RO.BiasAdd()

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

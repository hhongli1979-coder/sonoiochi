""" -*- coding: utf-8 -*- """
from mindspore.ops import operations as P
from mindspore import ops
from mindspore import dtype as mstype
from mindspore import Tensor
from mindspore import nn

class WithNLLLossCell(nn.Cell):
    r"""
    Cell with loss function.

    Wraps the network with loss function. This Cell accepts data and label as inputs and
    the computed loss will be returned.

    Args:
        backbone (Cell): The target network to wrap.
        loss_fn (Cell): The loss function used to compute loss.

    Inputs:
        - **data** (Tensor) - Tensor of shape :math:`(N, \ldots)`.
        - **label** (Tensor) - Tensor of shape :math:`(N, \ldots)`.

    Outputs:
        Tensor, a scalar tensor with shape :math:`()`.

    Supported Platforms:
        ``Ascend`` ``GPU``

    Examples:
        >>> net = Net()
        >>> loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=False)
        >>> net_with_criterion = nn.WithLossCell(net, loss_fn)
        >>>
        >>> batch_size = 2
        >>> data = Tensor(np.ones([batch_size, 1, 32, 32]).astype(np.float32) * 0.01)
        >>> label = Tensor(np.ones([batch_size, 10]).astype(np.float32))
        >>>
        >>> output_data = net_with_criterion(data, label)
    """

    def __init__(self, backbone, loss_fn):
        super().__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, data, label):
        mean,logvar = self._backbone(data)
        return self._loss_fn(label, mean, logvar)

    @property
    def backbone_network(self):
        """
        Returns the backbone network.

        Returns:
            Cell, the backbone network.
        """
        return self._backbone
class NLLLoss(nn.Cell):
    def __init__(self):
        super().__init__()
    def construct(self, y, mean, logvar):
        loss = 0.5*(P.Exp()((-1)*logvar)) * P.Square()(y - mean) + 0.5*logvar
        loss = P.ReduceMean()(loss)
        return loss

class WithMMDLossCell(nn.Cell):
    r"""
    Cell with loss function.

    Wraps the network with loss function. This Cell accepts data and label as inputs and
    the computed loss will be returned.

    Args:
        backbone (Cell): The target network to wrap.
        loss_fn (Cell): The loss function used to compute loss.

    Inputs:
        - **data** (Tensor) - Tensor of shape :math:`(N, \ldots)`.
        - **label** (Tensor) - Tensor of shape :math:`(N, \ldots)`.

    Outputs:
        Tensor, a scalar tensor with shape :math:`()`.

    Supported Platforms:
        ``Ascend`` ``GPU``

    Examples:
        >>> net = Net()
        >>> loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=False)
        >>> net_with_criterion = nn.WithLossCell(net, loss_fn)
        >>>
        >>> batch_size = 2
        >>> data = Tensor(np.ones([batch_size, 1, 32, 32]).astype(np.float32) * 0.01)
        >>> label = Tensor(np.ones([batch_size, 10]).astype(np.float32))
        >>>
        >>> output_data = net_with_criterion(data, label)
    """

    def __init__(self, backbone, loss_fn):
        super().__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, data, label):
        mean, logvar = self._backbone(data)
        # mean = mean + 0.1 * mnp.sqrt(mnp.exp(logvar))
        # return self._loss_fn(label, mean)
        return self._loss_fn(label, mean, logvar)

    @property
    def backbone_network(self):
        """
        Returns the backbone network.

        Returns:
            Cell, the backbone network.
        """
        return self._backbone

class MMDLoss(nn.Cell):
    """The mmd loss.

    Args:
        source_features: the ground truth
        target_features: the prediction value
    Attributes:
        loss_value: the nll loss result for the regression.
    """
    def __init__(self):
        super().__init__()
        self.sigmas = Tensor([1.0, 4.0, 8.0, 16.0, 24.0, 64.0],mstype.float32)
        self.print = ops.Print()
    def construct(self, source_features, target_features, logvar):
        loss_nll = 0.5*(P.Exp()((-1)*logvar)) * P.Square()(source_features - target_features) + 0.5*logvar
        loss_nll = P.ReduceMean()(loss_nll)
        loss_value = self.maximum_mean_discrepancy(
            source_features, target_features, self.sigmas)
        loss_value = loss_nll + 5 * loss_value

        return loss_value
    # def construct(self, source_features, target_features):
    #     loss_value = self.maximum_mean_discrepancy(
    #         source_features, target_features, self.sigmas)

    #     return loss_value
    def pairwise_distance(self, x, y):
        x = x.view(x.shape[0], x.shape[1], 1)
        y = y.transpose((1,0))
        output = P.Square()(x - y)
        output = P.ReduceSum()(P.Square()(x - y), 1)
        output = output.transpose((1,0))

        return output

    def gaussian_kernel_matrix(self, x, y, sigmas):
        """ calculating the kernel matrix """
        sigmas = sigmas.view(sigmas.shape[0], 1)
        beta = 1. / (2. * sigmas)
        dist = self.pairwise_distance(x, y)
        dist_ = dist.view(1, -1)
        s = P.MatMul()(beta, dist_)
        s = P.ReduceSum()(P.Exp()(-s), 0)
        s = s.reshape(dist.shape)
        # self.print(s)

        return s

    # def maximum_mean_discrepancy(self, x, y, kernel= gaussian_kernel_matrix):

    #     cost = P.ReduceMean()(kernel(x, x))
    #     cost += P.ReduceMean()(kernel(y, y))
    #     cost -= 2 * P.ReduceMean()(kernel(x, y))

    #     return cost
    def maximum_mean_discrepancy(self, x, y, sigmas):

        cost = P.ReduceMean()(self.gaussian_kernel_matrix(x, x, sigmas))
        # self.print(cost)
        cost += P.ReduceMean()(self.gaussian_kernel_matrix(y, y,sigmas))
        cost -= 2 * P.ReduceMean()(self.gaussian_kernel_matrix(x, y,sigmas))
        return cost
# np.random.seed(2)
# data_1 = Tensor(np.random.normal(loc=0,scale=100,size=(100,50)),mstype.float32)
# data_2 = Tensor(np.random.normal(loc=10,scale=10,size=(90,50)),mstype.float32)
# print("MMD Loss:",mmd_loss()(data_1,data_2))

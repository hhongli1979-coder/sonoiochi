# Copyright 2020 Huawei Technologies Co., Ltd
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
""" The loss functions """
from mindspore.ops import operations as P
from mindspore import ops
from mindspore import dtype as mstype
from mindspore import Tensor
from mindspore import nn

class DatasetGenerator:
    """The datasets generator"""
    def __init__(self, x, y):
        self.data = x
        self.label = y

    def __getitem__(self, index):
        return self.data[index], self.label[index]

    def __len__(self):
        return len(self.data)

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
    """The NLL loss.

    Args:
        y (Tensor): the ground truth.
        mean (Tensor): the predictive mean.
        logvar (Tensor): the predictive log variance.
    Attributes:
        loss_value: the NLL loss result for the regression.
    """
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
        source_features (Tensor): the ground truth
        target_features (Tensor): the prediction value
        logvar (Tensor): the predictive log variance.
    Attributes:
        loss_value: the mmd loss result for the regression.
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

        return s

    def maximum_mean_discrepancy(self, x, y, sigmas):
        cost = P.ReduceMean()(self.gaussian_kernel_matrix(x, x, sigmas))
        cost += P.ReduceMean()(self.gaussian_kernel_matrix(y, y,sigmas))
        cost -= 2 * P.ReduceMean()(self.gaussian_kernel_matrix(x, y,sigmas))
        return cost

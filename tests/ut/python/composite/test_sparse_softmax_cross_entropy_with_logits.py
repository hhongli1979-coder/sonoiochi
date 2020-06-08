import logging
import numpy as np
import mindspore.context as context
import mindspore.ops.composite as C
from mindspore import Tensor, Parameter
from mindspore.common.initializer import initializer
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore.nn.composite_ops import SparseSoftmaxCrossEntropyWithLogits

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True, device_target="Ascend")

class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.sp = SparseSoftmaxCrossEntropyWithLogits()

    def construct(self, features, labels):
        return self.sp(features, labels)

class NetGrad(Cell):
    def __init__(self):
        super(NetGrad, self).__init__()
        self.sp = SparseSoftmaxCrossEntropyWithLogits()

    def construct(self, features, labels, dout):
        return C.grad_all_with_sens(self.sp)(features, labels, dout)

class Net1(Cell):
    def __init__(self, is_grad=False):
        super(Net1, self).__init__()
        self.sp = P.SparseSoftmaxCrossEntropyWithLogits(is_grad=is_grad)

    def construct(self, features, labels):
        return self.sp(features, labels)

class NetGrad1(Cell):
    def __init__(self):
        super(NetGrad1, self).__init__()
        self.sp = P.SparseSoftmaxCrossEntropyWithLogits(is_grad=True)

    def construct(self, features, labels):
        return self.sp(features, labels)

# composite not inline funcGraph
def test_composite_sp():
    features = np.random.normal(0, 1, [32, 1001]).astype(np.float32)
    labels = np.abs(np.random.normal(0, 1, [32]).astype(np.int32))

    net1 = Net1()
    net = Net()

    cost1 = net1(Tensor(features), Tensor(labels))
    cost = net(Tensor(features), Tensor(labels))
    print("=======================================")
    print("features:\n{}".format(features))
    print("labels:\n{}".format(labels))
    print("cost:\n{}".format(cost))
    print("=======================================")
    print("cost1:\n{}".format(cost1))
    print("=======================================")

# composite not inline funcGraph
def test_composite_sp_grad():
    features = np.random.normal(0, 1, [32, 1001]).astype(np.float32)
    labels = np.abs(np.random.normal(0, 1, [32]).astype(np.int32))
    dout = np.random.normal(0, 1, [1]).astype(np.float32)

    net = NetGrad()
    net1 = NetGrad1()

    output_1, output_2 = net(Tensor(features), Tensor(labels), Tensor(dout))
    output1 = net1(Tensor(features), Tensor(labels))
    print("=======================================")
    print("features:\n{}".format(features))
    print("labels:\n{}".format(labels))
    print("dout:\n{}".format(dout))
    print("output_1:\n{}".format(output_1))
    print("output_2:\n{}".format(output_2))
    print("=======================================")
    print("output1:\n{}".format(output1))
    print("=======================================")

test_composite_sp()
#test_composite_sp_grad()

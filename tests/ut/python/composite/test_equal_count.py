import logging
import numpy as np
import mindspore.context as context
import mindspore.ops.composite as C
from mindspore import Tensor, Parameter
from mindspore.common.initializer import initializer
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore.nn.composite_ops import EqualCount

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True, device_target="Ascend")

class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.equal_count = EqualCount()

    def construct(self, x, y):
        return self.equal_count(x, y)

class Net1(Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.equal_count = P.EqualCount()

    def construct(self, x, y):
        return self.equal_count(x, y)

# composite not inline funcGraph
def test_equal_count():
    x = np.random.normal(0, 1, [32]).astype(np.int32)
    y = np.random.normal(0, 1, [32]).astype(np.int32)
    net1 = Net1()
    net = Net()

    output1 = net1(Tensor(x), Tensor(y))
    output = net(Tensor(x), Tensor(y))
    print("=======================================")
    print("x:\n{}".format(x))
    print("y:\n{}".format(y))
    print("output:\n{}".format(output))
    print("=======================================")
    print("output1:\n{}".format(output1))
    print("=======================================")

test_equal_count()

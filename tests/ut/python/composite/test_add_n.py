import logging
import numpy as np
import mindspore.context as context
import mindspore.ops.composite as C
import mindspore.common.dtype as DT
from mindspore import Tensor, Parameter
from mindspore.common.initializer import initializer
from mindspore.nn import Cell, Composite
from mindspore.ops import operations as P
from mindspore.common.api import Executor
from mindspore._checkparam import ParamValidator as validator
from mindspore._checkparam import Rel

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True, device_target="Ascend")

class AddN(Composite):
    def __init__(self):
        super(AddN, self).__init__()

    def construct(self, x, y):
        return P.AddN()((x, y)) + y

class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.add_n = AddN()

    def construct(self, x, y):
        return self.add_n(x, y)

class Net1(Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.add_n = P.AddN()
        self.add = P.TensorAdd()

    def construct(self, x, y):
        return self.add(self.add_n((x, y)), y)

# composite not inline funcGraph
def test_add_n():
    x = np.random.randn(1,3,3,4).astype(np.float32)
    y = np.random.randn(1,3,3,4).astype(np.float32)
    net = Net()
    net1 = Net1()

    output = net(Tensor(x), Tensor(y))
    output1 = net1(Tensor(x), Tensor(y))
    print("=======================================")
    print("x:\n{}".format(x))
    print("output:\n{}".format(output))
    print("output1:\n{}".format(output1))
    print("=======================================")

test_add_n()

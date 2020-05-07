import logging
import numpy as np
import mindspore.context as context
from mindspore import Tensor, Parameter
from mindspore.nn import Cell
from mindspore.ops import operations as P
import mindspore.ops.composite as C
from mindspore.ops.composite import GradOperation
from mindspore.nn.composite_ops import Mean

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True, device_target="Ascend")

class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.mean = Mean((2, 3), keep_dims=True)

    def construct(self, x):
        return self.mean(x)

class Net_grad(Cell):
    def __init__(self):
        super(Net_grad, self).__init__()
        self.mean = Mean((2, 3), keep_dims=True)

    def construct(self, x, dout):
        dout = C.grad_with_sens(self.mean)(x, dout)
        return dout

class Net1(Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.mean = P.ReduceMean(keep_dims=True)

    def construct(self, x):
        return self.mean(x, (-2, -1))

class Net_grad1(Cell):
    def __init__(self, network):
        super(Net_grad1, self).__init__()
        self.grad = GradOperation(name="get_all", get_all=True, sens_param=True)
        self.network = network

    def construct(self, input, output_grad):
        return self.grad(self.network)(input, output_grad)

# composite not inline funcGraph
def test_composite_mean():
    x = np.random.normal(0, 1, [2, 3, 2, 3]).astype(np.float32)
    net = Net()
    net1 = Net1()

    result = net(Tensor(x))
    result1 = net1(Tensor(x))
    print("=======================================")
    print("x:\n{}".format(x))
    print("result:\n{}".format(result))
    print("result1:\n{}".format(result1))
    print("=======================================")

def test_composite_mean_grad():
    x = np.random.normal(0, 1, [2, 3, 2, 3]).astype(np.float32)
    dout = np.random.normal(0, 1, [2, 3, 1, 1]).astype(np.float32)
    net = Net_grad()
    net1 = Net_grad1(Net1())

    result = net(Tensor(x), Tensor(dout))
    result1 = net1(Tensor(x), Tensor(dout))
    print("=======================================")
    print("x:\n{}".format(x))
    print("result:\n{}".format(result))
    print("result1:\n{}".format(result1))
    print("=======================================")

#test_composite_mean()
test_composite_mean_grad()

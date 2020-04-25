import logging
import numpy as np
import mindspore.context as context
from mindspore import Tensor, Parameter
from mindspore.common.initializer import initializer
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore.ops.composite import GradOperation
from mindspore.nn.composite_ops import FusedBatchNorm

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True, device_target="Ascend", enable_ir_fusion=False)

class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.bn = FusedBatchNorm()
        self.gamma = Parameter(initializer('ones', [4]), name='gamma')
        self.beta = Parameter(initializer('zeros', [4]), name='beta')
        self.mean = Parameter(initializer('ones', [4]), name='mean')
        self.variance = Parameter(initializer('zeros', [4]), name='variance')

    def construct(self, x):
        return self.bn(x, self.gamma, self.beta, self.mean, self.variance)

class Net_grad(Cell):
    def __init__(self):
        super(Net_grad, self).__init__()
        self.grad = GradOperation(name="get_all", get_all=True, sens_param=True)
        self.bn = Net()

    def construct(self, input, output_grad):
        return self.grad(self.bn)(input, output_grad)

class Net1(Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.bn = P.FusedBatchNorm()
        self.scale = Parameter(initializer('ones', [4]), name='scale')
        self.b = Parameter(initializer('zeros', [4]), name='b')
        self.mean = Parameter(initializer('ones', [4]), name='mean')
        self.variance = Parameter(initializer('zeros', [4]), name='variance')

    def construct(self, x):
        return self.bn(x, self.scale, self.b, self.mean, self.variance)

class Net_grad1(Cell):
    def __init__(self):
        super(Net_grad1, self).__init__()
        self.grad = GradOperation(name="get_all", get_all=True, sens_param=True)
        self.bn = Net1()

    def construct(self, input, output_grad):
        return self.grad(self.bn)(input, output_grad)

# composite not inline funcGraph
def test_composite_bn():
    x = np.random.normal(0, 1, [16, 4, 4, 4]).astype(np.float32)
    net = Net()
    #net1 = Net1()

    output = net(Tensor(x))
    # output1 = net1(Tensor(x))
    print("=======================================")
    print("x:\n{}".format(x))
    print("output:\n{}".format(output))
    print("=======================================")
    # print("x:\n{}".format(x))
    # print("output1:\n{}".format(output1))
    # print("=======================================")

def test_composite_bn_grad():
    x = np.random.normal(0, 1, [16, 4, 4, 4]).astype(np.float32)
    output_grad = np.random.normal(0, 1, [16, 4, 4, 4]).astype(np.float32)
    net = Net_grad()
    net1 = Net_grad1()

    output = net(Tensor(x), Tensor(output_grad))
    output1 = net1(Tensor(x), Tensor(output_grad))
    print("=======================================")
    print("x:\n{}".format(x))
    print("output_grad:\n{}".format(output_grad))
    print("output:\n{}".format(output))
    print("=======================================")
    print("output1:\n{}".format(output1))
    print("=======================================")

test_composite_bn()
#test_composite_bn_grad()

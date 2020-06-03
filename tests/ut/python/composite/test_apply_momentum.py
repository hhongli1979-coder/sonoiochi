import logging
import numpy as np
import mindspore.context as context
import mindspore.ops.composite as C
from mindspore import Tensor, Parameter
from mindspore.common.initializer import initializer
from mindspore.nn import Cell
from mindspore.ops import operations as P
from mindspore.ops.operations.composite_ops import ApplyMomentum

log = logging.getLogger("ME")
log.setLevel(level=logging.DEBUG)
context.set_context(mode=context.GRAPH_MODE, save_graphs=True, device_target="Ascend")

class Net(Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.apply_momentum = ApplyMomentum(learning_rate=0.01, momentum=0.9, gradient_scale=1024.0)
        self.variable = Parameter(initializer(
                                'normal', [2, 3, 3, 4]), name='variable')
        self.accumulation = Parameter(initializer(
                                'normal', [2, 3, 3, 4]), name='accumulation')
        self.gradient = Parameter(initializer(
                                'normal', [2, 3, 3, 4]), name='gradient')

    def construct(self):
        return self.apply_momentum(self.variable, self.accumulation, self.gradient)

class Net1(Cell):
    def __init__(self):
        super(Net1, self).__init__()
        self.apply_momentum = P.ApplyMomentum(gradient_scale=1024.0)

    def construct(self, variable, accumulation, learning_rate, gradient, momentum):
        return self.apply_momentum(variable, accumulation, learning_rate, gradient, momentum)

# composite not inline funcGraph
def test_composite_apply_momentum():
    # variable = np.random.normal(0, 1, [2, 3, 3, 4]).astype(np.float32)
    # accumulation = np.random.normal(0, 1, [2, 3, 3, 4]).astype(np.float32)
    # learning_rate = np.random.normal(0, 1, [1, ]).astype(np.float32)
    # gradient = np.random.normal(0, 1, [2, 3, 3, 4]).astype(np.float32)
    # momentum = np.random.normal(0, 1, [1, ]).astype(np.float32)

    net = Net()
    # net1 = Net1()

    fake_output = net()
    # output, accumulation_inplace, variable_inplace = net(Tensor(variable), \
    #       Tensor(accumulation), Tensor(learning_rate), Tensor(gradient), Tensor(momentum))
    # output1= net1(Tensor(variable), Tensor(accumulation), Tensor(learning_rate), \
    #       Tensor(gradient), Tensor(momentum))
    print("=======================================")
    print("accumulation_inplace:\n{}".format(net.accumulation.data))
    print("variable_inplace:\n{}".format(net.variable.data))
    print("=======================================")

test_composite_apply_momentum()

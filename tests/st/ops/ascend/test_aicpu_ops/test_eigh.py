import numpy as np
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops.Operation import P
from mindspore.ops.eigh import Eigh
from mindspore.ops.composite import GradOperation

context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")

class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        out_channel = 2
        kernel_size = 1
        self.eigh = P.Eigh(out_channel, kernel_size, mode=1, pad_mode='valid', pad=0, stride=1, dilation=1, group=1)
    
    def construct(self, x):
        return self.eigh(x)

def test_eigh():
    x = Tensor(np.array([[1, 2], [2, 3]]), mindspore.float32)
    expect = xxx
    eigh = Net()
    output = eigh(x)
    print(output)
    # assert (output.asnumpy() == expect).all()  # 判断算子结果是否符合预期
 
class Grad(nn.Cell):
    def __init__(self, network):
        super(Grad, self).__init__()
        self.grad = GradOperation(get_all=True, sens_param=True)
        self.network = network
        self.network.set_train()

    def construct(self, x):
        return self.grad(self.network)(x)

def test_eigh_grad():
    x = Tensor(np.array([[1, 2], [2, 3]]), mindspore.float32)
    # expect = xxx
   
    grad_net = Grad(Net())                  # 初始化反向网络
    grad_output = grad_net(x)                  # 给反向网络传参
    print(output)
    # assert (grad_output.asnumpy() == expect).all()  # 判断算子反向结果是否符合预期
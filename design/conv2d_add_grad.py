import mindspore as ms
from mindspore import Tensor, nn, ops
import numpy as np

# ms.set_context(device_target='Ascend')
ms.set_context(device_target='CPU')
#ms.set_context(mode=ms.GRAPH_MODE)
#ms.set_context(save_graphs=True, save_graphs_path='IRs')
ms.set_context(mode=ms.PYNATIVE_MODE)

class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 3, 4, has_bias=False, weight_init='normal')
        self.add = ops.Add()
        self.value = Tensor(np.ones([5], dtype=np.float32))
    
    def construct(self, x):
        t = self.conv(x)
        t = self.add(t, self.value)
        return t

# refer to tests/st/dynamic_shape/test_split.py

class GradNetWrtX(nn.Cell):
    def __init__(self, net):
        super(GradNetWrtX, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation()

    def construct(self, x):
        grad_fn = self.grad_op(self.net)
        return grad_fn(x)


net = Net()
x = Tensor(np.ones([1, 2, 8, 5]), ms.float32)
# y = net(x)
# print(y.asnumpy())

grad_net = GradNetWrtX(net)
z = grad_net(x)
print(z.asnumpy())

import mindspore as ms
from mindspore import Tensor, nn, ops
import numpy as np

# ms.set_context(device_target='Ascend')
ms.set_context(device_target='CPU')
#ms.set_context(mode=ms.GRAPH_MODE)
#ms.set_context(save_graphs=True, save_graphs_path='IRs')
ms.set_context(mode=ms.PYNATIVE_MODE)

@ms.jit
def matrix_mul(input, other):
    t = ops.ReduceSum()(input, axis=[0, 1])
    return ops.matmul(t, other)

class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 3, 4, has_bias=False, weight_init='normal')
        self.add = ops.Add()
        self.value = Tensor(np.ones([5], dtype=np.float32))
    
    def construct(self, x, y):
        t = self.conv(x)
        t = self.add(t, self.value)
        t = matrix_mul(t, y)
        return t

# refer to tests/st/dynamic_shape/test_split.py

class GradNetWrtX(nn.Cell):
    def __init__(self, net):
        super(GradNetWrtX, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation()

    def construct(self, x, y):
        grad_fn = self.grad_op(self.net)
        return grad_fn(x, y)


x = Tensor(np.ones([1, 2, 8, 5]), ms.float32)
y = Tensor(np.ones([5, 7]), ms.float32)
net = Net()
grad_net = GradNetWrtX(net)
z = grad_net(x, y)
print(z.asnumpy())

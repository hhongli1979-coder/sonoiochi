import mindspore as ms
from mindspore import nn, ops, Tensor
import numpy as np

class Net(nn.Cell):
    def __init__(self, align='RIGHT_LEFT'):
        super(Net, self).__init__()
        self.op = ops.MatrixSetDiagV3(align=align)
    def construct(self, x, diagonal, k):
        return self.op(x, diagonal, k)

net = Net()
input_x_dyn = Tensor(shape=[3,None], dtype=ms.float32)

diagonal = Tensor(np.array([[0, 9, 1],
                            [6, 5, 8],
                            [1, 2, 3],
                            [4, 5, 0]]), ms.float32)
k =Tensor(np.array([-1, 2]), mindspore.int32)

net.set_inputs(input_x_dyn, diagonal, k)

x = Tensor(np.array([[7, 7, 7, 7],
                    [7, 7, 7, 7],
                    [7, 7, 7, 7]]), ms.float32)

out = net(x, diagonal, k)
print(out)
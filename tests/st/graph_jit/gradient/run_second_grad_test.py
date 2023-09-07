import numpy as np
import mindspore as ms
from mindspore import jit, Tensor, nn, ops


class Test_second_grad():
    def test_run(self):
        class Net(nn.Cell):
            def __init__(self):
                super(Net, self).__init__()
                self.sin = ops.Sin()
                self.cos = ops.Cos()

            @jit(mode="PIJit")
            def construct(self, x, y):
                out1 = self.sin(x) - self.cos(y)
                out2 = self.cos(x) - self.sin(y)
                return out1, out2

        x_train = Tensor(np.array([3.1415926]), dtype=ms.float32)
        y_train = Tensor(np.array([3.1415926]), dtype=ms.float32)
        net = Net()
        firstgrad = ops.grad(net, grad_position=(0, 1))
        secondgrad = ops.grad(firstgrad, grad_position=(0, 1))
        output = secondgrad(x_train, y_train)

        assert np.around(output[0].asnumpy(), decimals=2) == np.array([1])
        assert np.around(output[1].asnumpy(), decimals=2) == np.array([-1])

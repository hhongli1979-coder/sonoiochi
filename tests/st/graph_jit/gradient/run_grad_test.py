import numpy as np
import torch
from mindspore import jit, jit_class, Tensor, nn, ops, Parameter, ParameterTuple, context
from mindspore.ops.composite import GradOperation


class Test_grad():

    def test_run(self):

        @jit_class
        class UserDefinedNet:
            def __init__(self):
                self.value = 10

            @jit(mode="PIJit")
            def func(self, t):
                return 2 * t

        class Net(nn.Cell):
            def __init__(self):
                super(Net, self).__init__()
                self.net = UserDefinedNet()
                self.z = Parameter(
                    Tensor(np.array([1.0], np.float32)), name='z')

            @jit(mode="PIJit")
            def construct(self, x, y):
                x = x * self.z
                x = ops.matmul(x, y)
                x = self.net.value + self.net.func(x)
                x = x + x
                return x

        class GradNetWrtInputsAndParams(nn.Cell):
            def __init__(self, net):
                super(GradNetWrtInputsAndParams, self).__init__()
                self.net = net
                self.params = ParameterTuple(net.trainable_params())
                self.grad_op = GradOperation(get_all=True, get_by_list=True)

            @jit(mode="PIJit")
            def construct(self, x, y):
                gradient_function = self.grad_op(self.net, self.params)
                return gradient_function(x, y)

        class TorchUserDefinedNet:
            def __init__(self):
                self.value = 10

            @classmethod
            def func(cls, t):
                return 2 * t

        class TorchNet(torch.nn.Module):
            def __init__(self):
                super(TorchNet, self).__init__()
                self.net = TorchUserDefinedNet()
                self.z = torch.nn.parameter.Parameter(torch.tensor(
                    [1.0], dtype=torch.float32, requires_grad=True))

            def forward(self, x, y):
                x = x * self.z
                x = torch.matmul(x, y)
                x = self.net.value + self.net.func(x)
                x = x + x
                return x

        context.set_context(mode=context.PYNATIVE_MODE)
        x = np.random.randn(2, 2, 3).astype(np.float32)
        y = np.random.randn(2, 3, 2).astype(np.float32)
        x_ms = Tensor(x)
        y_ms = Tensor(y)
        net = Net()
        out_ms = net(x_ms, y_ms)
        grad_ms = GradNetWrtInputsAndParams(Net())(x_ms, y_ms)

        torch_net = TorchNet()
        x_pt = torch.from_numpy(x)
        x_pt.requires_grad = True
        y_pt = torch.from_numpy(y)
        y_pt.requires_grad = True
        s = torch.from_numpy(np.ones([2, 2, 2]))
        out_pt = torch_net(x_pt, y_pt)
        out_pt.backward(s)

        assert np.allclose(
            out_ms.asnumpy(), out_pt.detach().numpy(), 0.0001, 0.0001)
        assert np.allclose(grad_ms[0][0].asnumpy(),
                           x_pt.grad.detach().numpy(), 0.0001, 0.0001)
        assert np.allclose(grad_ms[0][1].asnumpy(),
                           y_pt.grad.detach().numpy(), 0.0001, 0.0001)
        assert np.allclose(grad_ms[1][0].asnumpy(),
                           torch_net.z.grad.detach().numpy(), 0.0001, 0.0001)

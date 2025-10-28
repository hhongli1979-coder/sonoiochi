# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
test high grad of control flow.
"""
import numpy as np
import random
import mindspore.ops.operations as op
import mindspore as ms
from mindspore.common import dtype as mstype
from mindspore import Tensor, context, nn, jit
from grad import GradOfFirstInput
from grad import HighGrad
from tests.mark_utils import arg_mark

context.set_context(jit_config={"jit_level": "O0"})

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_highgrad_control_if_mul():
    """
    Feature: control flow.
    Description: high grad.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        """
        test net.
        """
        def __init__(self):
            super().__init__()
            self.mul = op.Mul()
            self.scalar1 = Tensor(1, ms.float32)
            self.scalar2 = Tensor(-1, ms.float32)

        @jit(backend="ms_backend")
        def construct(self, x):
            if x < 0:
                out = self.mul(x, self.scalar1)
            else:
                out = self.mul(x, self.scalar2)
            return out

    net = Net()
    input_x = Tensor(2, ms.float32)
    grad_net = HighGrad(net, [GradOfFirstInput, GradOfFirstInput])
    grad = grad_net(input_x)
    assert (grad.asnumpy() == np.array([0]).astype(np.float32)).all()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_highgrad_control_if_square():
    """
    Feature: control flow.
    Description: high grad.
    Expectation: No exception.
    """
    class Net(nn.Cell):
        """
        test net.
        """
        def __init__(self):
            super().__init__()
            self.mul = op.Mul()

        @jit(backend="ms_backend")
        def construct(self, x):
            if x < 0:
                out = self.mul(x, x)
            else:
                out = self.mul(x, x)
            return out

    net = Net()
    input_x = Tensor(2, ms.float32)
    grad_net = HighGrad(net, [GradOfFirstInput, GradOfFirstInput])
    out = grad_net(input_x)
    assert np.allclose(out.asnumpy(), 2, 0.001, 0.001)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_highgrad_control_elif():
    """
    Feature: control flow.
    Description: high grad.
    Expectation: No exception.
    """

    class NetWithElif(nn.Cell):
        """
        test net.
        """
        def __init__(self):
            super().__init__()
            self.square = op.Square()
            self.mul = op.Mul()
            self.add = op.TensorAdd()

        @jit(backend="ms_backend")
        def construct(self, x):
            """
            graph func.
            """
            if x < -1:
                out = self.square(x)
            elif x < 1:
                sum_x = self.add(x, x)
                out = self.mul(sum_x, x)
            else:
                out = self.mul(x, x)
                out = self.mul(out, x)
            return out

    net = NetWithElif()
    input_np = 2 * np.random.randn(1).astype(np.float32)
    input_x = Tensor(input_np)
    grad_net = HighGrad(net, [GradOfFirstInput, GradOfFirstInput])
    grad = grad_net(input_x)
    if input_np < -1:
        assert (grad.asnumpy() == np.array([2]).astype(np.float32)).all()
    elif input_np < 1:
        assert (grad.asnumpy() == np.array([4]).astype(np.float32)).all()
    else:
        assert np.allclose(grad.asnumpy(), 6 * input_np, 0.001, 0.001)


class NetWithIfGreater(nn.Cell):
    """
    test net.
    """
    def __init__(self):
        super().__init__()
        self.mul = op.Mul()

    @jit(backend="ms_backend")
    def construct(self, x, y):
        if x > y:
            product = self.mul(x, x)
            out = self.mul(product, y)
        else:
            product = self.mul(x, y)
            out = self.mul(product, y)
        return out


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_highgrad_control_if_greater():
    """
    Feature: control flow.
    Description: high grad.
    Expectation: No exception.
    """
    net = NetWithIfGreater()
    input_x = Tensor(2, ms.float32)
    input_y = Tensor(-3, ms.float32)
    grad_net = HighGrad(net, [GradOfFirstInput, GradOfFirstInput])
    grad = grad_net(input_x, input_y)
    assert (grad.asnumpy() == np.array([-6]).astype(np.float32)).all()


class LayerSin(nn.Cell):
    """
    test net.
    """
    def __init__(self):
        super().__init__()
        self.op = op.Sin()

    @jit(backend="ms_backend")
    def construct(self, input_x):
        return self.op(input_x)

class LayerCos(nn.Cell):
    """
    test net.
    """
    def __init__(self):
        super().__init__()
        self.op = op.Cos()

    @jit(backend="ms_backend")
    def construct(self, input_x):
        return self.op(input_x)


class WhileGradNet(nn.Cell):
    """
    test net.
    """
    def __init__(self, order):
        super().__init__()
        self.mul = op.Mul()
        self.order = order

    @jit(backend="ms_backend")
    def construct(self, input_x):
        output = input_x
        count = 0
        while count < self.order:
            output = self.mul(output, input_x)
            count = count + 1
        return output


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_highgrad_control_while():
    """
    Feature: control flow.
    Description: high grad.
    Expectation: No exception.
    """
    order = random.randint(2, 8)
    input_np = 10 * np.random.randn(3, 4, 5).astype(np.float32)
    net = WhileGradNet(order)
    grad_list = [GradOfFirstInput, GradOfFirstInput]
    grad_net = HighGrad(net, grad_list)
    out = grad_net(Tensor(input_np))
    print(out)


class LayerInputFinalNet(nn.Cell):
    """
    test net.
    """
    def __init__(self, layer1, layer2):
        super().__init__()
        self.layer1 = layer1
        self.layer2 = layer2
        self.funcs = (self.layer1, self.layer2)

    @jit(backend="ms_backend")
    def construct(self, input_x, i):
        output = self.funcs[i](input_x)
        return output


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_highgrad_switch_layer_grad():
    """
    Feature: control flow.
    Description: high grad.
    Expectation: No exception.
    """
    func1 = LayerSin()
    func2 = LayerCos()
    net = LayerInputFinalNet(func1, func2)
    input_np = np.array([0, 0]).astype(np.float32)
    index = Tensor(0, mstype.int32)
    grad_net = HighGrad(net, [GradOfFirstInput, GradOfFirstInput], sens_param=False)
    out = grad_net(Tensor(input_np), index)
    assert np.allclose(out.asnumpy(), [0, 0], 0.001, 0.001)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_highgrad_grad_in_switch_layer():
    """
    Feature: control flow.
    Description: high grad.
    Expectation: No exception.
    """
    func1 = LayerSin()
    func2 = LayerCos()
    grad_func1 = HighGrad(func1, [GradOfFirstInput, GradOfFirstInput], sens_param=False)
    grad_func2 = HighGrad(func2, [GradOfFirstInput, GradOfFirstInput], sens_param=False)
    net = LayerInputFinalNet(grad_func1, grad_func2)
    input_np = np.array([0, 0]).astype(np.float32)
    index = Tensor(0, mstype.int32)
    out = net(Tensor(input_np), index)
    assert np.allclose(out.asnumpy(), [0, 0], 0.001, 0.001)

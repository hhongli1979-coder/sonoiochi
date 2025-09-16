import os
import pytest
import numpy as np
import mindspore as ms
from mindspore import mutable
from mindspore import jit, ops
from mindspore import Tensor, Parameter
from mindspore.nn import Cell
from mindspore.common.initializer import One, Normal

from tests.mark_utils import arg_mark

print("temp")
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_hiar_addr_to_remote():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """

    @jit
    def foo(x):
        x = ops.auto_generate.ToRemote()(x)
        return x

    x = Tensor([1, 2, 3, 4])
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 4)))
    assert ret.device == "Ascend:0"

    # 不同维度
    x = Tensor(shape = (6), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6)))
    assert ret.device == "Ascend:0"

    x = Tensor(shape = (6,7), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6,7)))
    assert ret.device == "Ascend:0"

    x = Tensor(shape = (6,7,8), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6,7,8)))
    assert ret.device == "Ascend:0"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_hiar_addr_prefetch():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '1'

    @jit
    def foo(x):
        x = ops.auto_generate.Prefetch()(x,)
        return x

    x = Tensor([1, 2, 3, 4])
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 4)))

    # 不同维度
    x = Tensor(shape = (6), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6)))
    assert ret.device == "Ascend:0"

    x = Tensor(shape = (6,7), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6,7)))
    assert ret.device == "Ascend:0"

    x = Tensor(shape = (6,7,8), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6,7,8)))
    assert ret.device == "Ascend:0"

    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '0'


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_hiar_addr_detach():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '1'

    @jit
    def foo(x):
        x = ops.auto_generate.ToRemote()(x)
        x = ops.auto_generate.Detach()(x)
        x = ops.auto_generate.Detach()(x)
        return x

    x = Tensor([1, 2, 3, 4])
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 4)))

    # 不同维度
    x = Tensor(shape = (6), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6)))

    x = Tensor(shape = (6,7), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6,7)))

    x = Tensor(shape = (6,7,8), dtype=ms.float32, init=One())
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.ones((6,7,8)))

    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '0'


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_hiar_addr_prefetch():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '1'

    @jit
    def foo(x):
        y = ops.auto_generate.ToRemote()(x)
        a = ops.auto_generate.Detach()(x)
        b = ops.depend(y, a)
        c = ops.auto_generate.Detach()(x)
        return x

    x = Tensor([1, 2, 3, 4])
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 4)))
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '0'



@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_hiar_addr_grad_load_forward():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '1'

    @jit
    def foo(x):
        y = ops.relu(x)
        y = ops.auto_generate.GradLoad()(y, x)
        return y

    x = Tensor([1, 2, 3, 4], dtype=ms.int32)
    ret = foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 2, 3, 4)))
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '0'


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_hiar_addr_grad_load_grad():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '1'

    def foo(x):
        y = ops.relu(x)
        y = ops.auto_generate.GradLoad()(y, x, (), False)
        return y

    @jit
    def grad_foo(x):
        return ops.grad(foo)(x)

    x = Tensor([1, 2, 3, 4], dtype=ms.int32)
    ret = grad_foo(x)
    assert np.all(ret.asnumpy() == np.array((1, 1, 1, 1)))
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '0'


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_hiar_addr_in_for_variable_loop():
    """
    Feature: Remote memory base operator
    Description: Base scene.
    Expectation: No Exception.
    """
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '1'

    class Net(Cell):
        def __init__(self):
            super(Net, self).__init__()
            self.param_a = Parameter(Tensor([1, 1, 1], dtype=ms.int32), name="param_a")
            self.param_b = Parameter(Tensor([1, 1, 1], dtype=ms.int32), name="param_b")
            self.param_c = Parameter(Tensor([1, 1, 1], dtype=ms.int32), name="param_c")
            self.params = self.trainable_params()
            self.prefetch = ops.auto_generate.Prefetch()
            self.depend = ops.Depend()
            self.detach = ops.auto_generate.Detach()

        @jit
        def construct(self, a, b, c, d):
            m = (a, b, c)
            a = Tensor([0, 0, 0])
            for i in range(d):
                prefetch_result = self.prefetch(self.params[i], sync=False)
                cur = self.depend(m[i], prefetch_result)
                a = a + cur + self.params[i]
                detach_result = self.detach(m[i], sync=False)
                a = self.depend(a, detach_result)
            return a

    x = Tensor([1, 1, 1], dtype=ms.int32)
    y = Tensor([1, 1, 1], dtype=ms.int32)
    z = Tensor([1, 1, 1], dtype=ms.int32)
    d = mutable(3)
    net = Net()
    ret = net(x, y, z, d)
    assert np.all(ret.asnumpy() == np.array((6, 6, 6)))
    os.environ['MS_DEV_ENABLE_REMOTE_MEMORY'] = '1'


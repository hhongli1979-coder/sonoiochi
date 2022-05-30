import numpy as np
import pytest
import mindspore
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype 
from mindspore.common.api import ms_function
from mindspore.ops.functional import grad
import mindspore.ops.operations as op
import mindspore.nn as nn
from mindspore.ops import composite as C


class NextAfterNet(nn.Cell):
    def __init__(self):
        super(NextAfterNet, self).__init__()
        self.nextafter = op.NextAfter()

    def construct(self, x, y):
        return self.nextafter(x, y) 


'''
TEST_SUMMARY: test NextAfter with input shape 1D, dtype=float32
'''


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.asarray([0.0]), mindspore.float32)
    y = Tensor(np.asarray([0.1]), mindspore.float32)
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert output == 1.4013e-45
    assert type == 'float32'


'''
TEST_SUMMARY: test NextAfter with input shape 2D, dtype=float64
'''


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_2D():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.random.uniform(0, 1, (1, 2)), dtype=mstype.float64)
    y = Tensor(np.random.uniform(0, 1, (1, 2)), dtype=mstype.float64)
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float64'


'''
TEST_SUMMARY: test grad ;test NextAfter with input shape 3D, dtype=float32
'''


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_3D():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.random.uniform(0, 1, (1, 2, 2)), dtype=mstype.float32)
    y = Tensor(np.random.uniform(0, 1, (1, 2, 2)), dtype=mstype.float32)
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float32'


'''
TEST_SUMMARY: test grad ;test NextAfter with input shape 4D, dtype=float64
'''


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float64_4D():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2)), dtype=mstype.float64)
    y = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2)), dtype=mstype.float64)
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float64'


'''
TEST_SUMMARY: test grad ;test NextAfter with input shape 5D, dtype=float32
'''


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_5D():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2, 2)), dtype=mstype.float32)
    y = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2, 2)), dtype=mstype.float32)
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float32'


'''
TEST_SUMMARY: test grad ;test NextAfter with input shape 6D, dtype=float64
'''


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_6D():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2, 2, 2)), dtype=mstype.float64)
    y = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2, 2, 2)), dtype=mstype.float64)
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float64'


'''
TEST_SUMMARY: test grad ;test NextAfter with input shape 7D, dtype=float64
'''


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_nextafter_float32_7D():
    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    x = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2, 2, 2, 2)), dtype=mstype.float64)
    y = Tensor(np.random.uniform(0, 1, (1, 2, 2, 2, 2, 2, 2)), dtype=mstype.float64)
    net = NextAfterNet()
    output = net(x, y)
    type = output.asnumpy().dtype
    assert type == 'float64'

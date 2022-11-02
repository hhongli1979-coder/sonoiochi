import numpy as np
import pytest
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context


class Net(nn.Cell):
    def construct(self, x, dim):
        return x.stride(dim)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize('dim', [None, -2, 1])
def test_stride(mode, dim):
    """
    Feature: tensor.stride()
    Description: Verify the result of tensor.stride
    Expectation: success
    """
    context.set_context(mode=mode)
    net = Net()
    arr = np.arange(12).reshape((4, 3))
    x = Tensor(arr)
    output = net(x, dim)
    if dim is None:
        expected = (3, 1)
    elif dim == -2:
        expected = 3
    else:
        expected = 1
    assert output == expected

import numpy as np
import pytest
import mindspore.nn as nn
from mindspore import Tensor
from mindspore import context


class Net(nn.Cell):
    def construct(self, x, dim0, dim1):
        return x.swapdims(dim0, dim1)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
def test_swapdims(mode):
    """
    Feature: tensor.swapdims()
    Description: Verify the result of tensor.swapdims
    Expectation: success
    """
    context.set_context(mode=mode)
    net = Net()
    arr = np.arange(9).reshape((3, 3))
    x = Tensor(arr)
    output = net(x, 0, 1)
    expected = np.array([[0, 3, 6], [1, 4, 7], [2, 5, 8]])
    assert np.allclose(output.asnumpy(), expected)

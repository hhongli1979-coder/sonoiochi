import pytest

import mindspore as ms
from mindspore import Tensor
from mindspore import context
from mindspore import ops
import mindspore.nn as nn
from mindspore.ops import min_ex

class MinWithOneElementNet(nn.Cell):
    def construct(self, x):
        return min_ex(x)

class MinWithThreeElementNet(nn.Cell):
    def construct(self, x, dim, keepdim):
        return min_ex(x, dim, keepdim)

class MinimumNet(nn.Cell):
    def construct(self, x, y):
        return min_ex(x, y)

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_min_one_element(mode):
    """
    Feature: Test min_ex ops api with one element.
    Description: Test min_ex ops api with three element for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = MinWithOneElementNet()
    x = Tensor([[1, 20, 5],
                [67, 8.1, 9],
                [130, 24, 15]], dtype=ms.float32)
    output = net(x)
    expected = Tensor(1.0, dtype=ms.float32)
    assert (ops.equal(output, expected)).all()

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_min_three_element(mode):
    """
    Feature: Test min_ex ops api with three element.
    Description: Test min_ex ops api with three element for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = MinWithThreeElementNet()
    x = Tensor([[1, 2, 3, 4],
                [5, 4, 3, 2],
                [3.1, 2.7, 9.2, 1],
                [3, 100, 2, 4]], dtype=ms.float32)
    dim = 0
    keepdim = False
    output = net(x, dim, keepdim)
    expected = Tensor([1, 2, 2, 1], dtype=ms.float32)
    assert (ops.equal(output[0], expected)).all()

    dim = 1
    keepdim = True
    output = net(x, dim, keepdim)
    expected = Tensor([[1], [2], [1], [2]], dtype=ms.float32)
    assert (ops.equal(output[0], expected)).all()

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_minimum(mode):
    """
    Feature: Test min_ex ops api with two tensors as minimum.
    Description: Test min_ex ops api with two tensors as minimum for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = MinimumNet()
    x = Tensor([1, 2, 3, 4], dtype=ms.float32)
    y = Tensor([0, 3, 5.1, 1], dtype=ms.float32)
    output = net(x, y)
    expected = Tensor([0, 2, 3, 1], dtype=ms.float32)
    assert (ops.equal(output, expected)).all()

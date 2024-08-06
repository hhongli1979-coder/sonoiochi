import pytest

import mindspore as ms
from mindspore import Tensor
from mindspore import context
from mindspore import ops
import mindspore.nn as nn
from mindspore.ops import max_ex


class MaxWithOneElementNet(nn.Cell):
    def construct(self, x):
        return max_ex(x)


class MaxWithThreeElementNet(nn.Cell):
    def construct(self, x, axis, dim):
        return max_ex(x, axis, dim)


class MaximumNet(nn.Cell):
    def construct(self, x, y):
        return max_ex(x, y)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_max_one_element(mode):
    """
    Feature: Test max_ex ops api with one element.
    Description: Test max_ex ops api with one element for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = MaxWithOneElementNet()
    x = Tensor([[1.3, 12, 5, 4],
                [3, 4, 5, 6],
                [1.3, 5.4, 2.1, 7.9],
                [0, 0, 0, 0]], dtype=ms.float32)
    output = net(x)
    expected = Tensor(12, dtype=ms.float32)
    assert (ops.equal(output, expected)).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_max_three_element(mode):
    """
    Feature: Test max_ex ops api with three element.
    Description: Test max_ex ops api with three element for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = MaxWithThreeElementNet()
    x = Tensor([[1, 2, 3, 4],
                [5, 4, 3, 2],
                [3.1, 2.7, 9.2, 1],
                [3, 100, 2, 4]], dtype=ms.float32)
    dim = 0
    keepdim = False
    output = net(x, dim, keepdim)
    expected = Tensor([5, 100, 9.2, 4], dtype=ms.float32)
    assert (ops.equal(output[0], expected)).all()

    dim = 1
    keepdim = True
    output = net(x, dim, keepdim)
    expected = Tensor([[4], [5], [9.2], [100]], dtype=ms.float32)
    assert (ops.equal(output[0], expected)).all()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_maximum(mode):
    """
    Feature: Test max_ex ops api with two tensors as maximum.
    Description: Test max_ex ops api with two tensors as maximum for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = MaximumNet()
    x = Tensor([1, 2, 3, 4], dtype=ms.float32)
    y = Tensor([0, 3, 5.1, 1], dtype=ms.float32)
    output = net(x, y)
    expected = Tensor([1, 3, 5.1, 4], dtype=ms.float32)
    assert (ops.equal(output, expected)).all()

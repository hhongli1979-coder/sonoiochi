import pytest
#c
import mindspore as ms
from mindspore import Tensor
from mindspore import context
from mindspore import ops
import mindspore.nn as nn
from mindspore.ops import argmax_ex


class ArgmaxWithOneElementNet(nn.Cell):
    def construct(self, x):
        return argmax_ex(x)

class ArgmaxWithTwoElementNet(nn.Cell):
    def construct(self, x, dim):
        return argmax_ex(x, dim)
        # return argmax_ex(x, dim ,False)

class ArgmaxWithThreeElementNet(nn.Cell):
    def construct(self, x, dim, keepdim = False):
        return argmax_ex(x, dim, keepdim)




@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_argmax_one_element(mode):
    """
    Feature: Test max_ex ops api with one element.
    Description: Test max_ex ops api with one element for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = ArgmaxWithOneElementNet()
    x = Tensor([[1, 20, 5], 
                [67, 8, 9], 
                [130, 24, 15]], dtype=ms.float32)
    output = net(x)
    expected = Tensor(6, dtype=ms.int64)
    assert (ops.equal(output, expected)).all


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_argmax_two_element(mode):
    """
    Feature: Test max_ex ops api with two tensors as maximum.
    Description: Test max_ex ops api with two tensors as maximum for Graph and PyNative modes.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=mode)
    net = ArgmaxWithTwoElementNet()
    x = Tensor([[1, 20, 5], 
                [67, 8, 9], 
                [130, 24, 15]], dtype=ms.float32)
    dim = 1
    output = net(x, dim)
    expected = Tensor([1,0,0], dtype=ms.int64)
    assert (ops.equal(output, expected)).all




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
    net = ArgmaxWithThreeElementNet()
    x = Tensor([[1, 20, 5], 
                [67, 8, 9], 
                [130, 24, 15]], dtype=ms.float32)
    dim = 1
    keepdim = True
    output = net(x, dim, keepdim)
    expected = Tensor([[1], [0], [0]], dtype=ms.int64)
    assert (ops.equal(output[0], expected)).all


if __name__ == "__main__":
    pytest.main([__file__])
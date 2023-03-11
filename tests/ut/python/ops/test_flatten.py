import numpy as np
import mindspore as ms
from mindspore import nn, Tensor
import pytest


class Net(nn.Cell):
    def construct(self, x, start, end):
        return flatten(x, start, end)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_flatten(mode):
    """
    Feature: ops.flatten
    Description: Verify the result of flatten
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net()

    x = Tensor([[[[1, 2],
                  [3, 4]],
                 [[5, 6],
                  [7, 8]]]], mindspore.float32)

    output1 = net(x, 1, 2)
    expect_output1 = [[[1., 2.],
                       [3., 4.],
                       [5., 6.],
                       [7., 8.]]]

    output2 = net(x, 1, -2)
    expect_output2 = [[[1., 2.],
                       [3., 4.],
                       [5., 6.],
                       [7., 8.]]]

    output3 = net(x, 1, 1)
    expect_output3 = [[[[1., 2.],
                        [3., 4.]],
                       [[5., 6.],
                        [7., 8.]]]]

    assert np.allclose(output1.asnumpy(), expect_output1)
    assert np.allclose(output2.asnumpy(), expect_output2)
    assert np.allclose(output3.asnumpy(), expect_output3)

    with pytest.raises(ValueError):
        net(x, 1, 100)
    with pytest.raises(ValueError):
        net(x, -1, -5)
    with pytest.raises(ValueError):
        net(x, -1, -3)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_flatten_scalar_or_empty_tensor(mode):
    """
    Feature: ops.flatten
    Description: Verify the result of flatten when the input Tensor is scalar Tensor or empty Tensor.
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net()

    x = Tensor(1.)
    output1 = net(x, 0, 0)
    expect_output1 = [1.]

    output2 = net(x, 0, -1)
    expect_output2 = [1.]

    y = Tensor([])
    output3 = net(y, 0, 0)
    expect_output3 = []

    output4 = net(y, -1, -1)
    expect_output4 = []

    assert np.allclose(output1.asnumpy(), expect_output1)
    assert np.allclose(output2.asnumpy(), expect_output2)
    assert np.allclose(output3.asnumpy(), expect_output3)
    assert np.allclose(output4.asnumpy(), expect_output4)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_arm_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_flatten_dynamic(mode):
    """
    Feature: ops.flatten
    Description: test flatten in dynamic shape.
    Expectation: success
    """
    ms.set_context(mode=mode)
    net = Net()
    x = Tensor([[[[1, 2],
                  [3, 4]],
                 [[5, 6],
                  [7, 8]]]], mindspore.float32)

    x_dyn = ms.Tensor(shape=[None, 2, 2, 2], dtype=x.dtype)
    net.set_inputs(x_dyn, 1, 2)


    output = net(x, 1, 2)
    expect_output = [[[1., 2.],
                      [3., 4.],
                      [5., 6.],
                      [7., 8.]]]
    assert np.allclose(output.asnumpy(), expect_output)

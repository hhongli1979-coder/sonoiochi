import numpy as np
import pytest
from tests.st.utils import test_utils
from mindspore import ops
from mindspore import Tensor
import mindspore as ms

ms.context.set_context(ascend_config={"precision_mode": "force_fp32"})

@test_utils.run_with_cell
def fmax_forward_func(x, y):
    return ops.fmax(x, y)

@test_utils.run_with_cell
def fmax_backward_func(x, y):
    return ops.grad(fmax_forward_func, (0, 1))(x, y)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_fmax_forward(mode):
    """
    Feature: Ops.
    Description: test op fmax.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = Tensor(np.array([1, 2, 3]).astype('float32'))
    y = Tensor(np.array([2, 1, 4]).astype('float32'))
    out = fmax_forward_func(x, y)
    expect = np.fmax(x.asnumpy(), y.asnumpy())
    assert np.allclose(out.asnumpy(), expect)

@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_fmax_backward(mode):
    """
    Feature: Auto grad.
    Description: test auto grad of op fmax.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    x = Tensor(np.array([1, 2, 3]).astype('float32'))
    y = Tensor(np.array([2, 1, 4]).astype('float32'))
    grads = fmax_backward_func(x, y)
    expect = np.array([0, 0, 1]).astype('float32')
    assert np.allclose(grads[0].asnumpy(), expect)  
    expect = np.array([1, 0, 0]).astype('float32')
    assert np.allclose(grads[1].asnumpy(), expect)  
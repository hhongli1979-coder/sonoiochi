import numpy as onp
import pytest
from mindspore.train.metrics import Loss
from mindspore import Tensor, jit


def match_array(actual, expected, error=0, err_msg=''):

    if isinstance(actual, int):
        actual = onp.asarray(actual)

    if isinstance(actual, Tensor):
        actual = actual.asnumpy()

    if isinstance(expected, (int, tuple)):
        expected = onp.asarray(expected)

    if isinstance(expected, Tensor):
        expected = expected.asnumpy()

    if error > 0:
        onp.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


@jit(mode="PIJit")
def metrics_loss_input_tensor():
    inputs = onp.array([0.1, 0.2, 0.3, 0.4])
    loss = Loss()
    loss.clear()
    for k in range(len(inputs)):
        loss.update(Tensor(inputs[k]))
    result1 = loss.eval()
    result2 = loss(inputs)
    return result1, result2


@jit(mode="PIJit")
def metrics_loss_input_list():
    inputs = onp.array([0.1, 0.2, 0.3, 0.4])
    loss = Loss()
    loss.clear()
    for k in range(len(inputs)):
        loss.update(Tensor([inputs[k]]))
    result1 = loss.eval()
    result2 = loss(inputs)
    return result1, result2


@jit(mode="PIJit")
def metrics_loss_input_array():
    inputs = onp.array([0.5, 0.5])
    loss = Loss()
    loss.clear()
    for k in range(len(inputs)):
        loss.update(onp.array(inputs[k]))
    result1 = loss.eval()
    result2 = loss(inputs)
    return result1, result2


@jit(mode="PIJit")
def metrics_loss_input_vector():
    inputs = [0.1, 0.2, 0.3, 0.4]
    loss = Loss()
    loss.clear()
    loss.update(inputs)
    result1 = loss.eval()
    result2 = loss(inputs)
    return result1, result2


@jit(mode="PIJit")
def metrics_loss_increame_update():
    inputs = [0.1, 0.2, 0.3, 0.4]
    loss = Loss()
    loss.clear()
    loss.clear()
    loss.update(inputs)
    inputs2 = [0.1, 0.1, 0.3, 0.2, 0.3]
    loss.update(inputs2)
    result1 = loss.eval()
    result2 = loss.eval()
    return result1, result2


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_tensor])
def test_metrics_loss_input_tensor(ms_func):
    """
    Feature: Testing "Loss" function with Tensor inputs
    Description: Evaluate the "Loss" function with Tensor inputs
    and compare the result of the evaluation methods.
    Expectation: The loss calculated from both methods should match.
    """
    ms_func()


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_list])
def test_metrics_loss_input_list(ms_func):
    """
    Feature: Testing "Loss" function with List inputs
    Description: Evaluate the "Loss" function with List inputs
    and compare the result of the evaluation methods.
    Expectation: The loss calculated from both methods should match.
    """
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_array])
def test_metrics_loss_input_array(ms_func):
    """
    Feature: Testing "Loss" function with ndarray inputs
    Description: Evaluate the "Loss" function with ndarray inputs
    and compare the result of the evaluation methods.
    Expectation: The loss calculated from both methods should match.
    """
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_vector])
def test_metrics_loss_input_vector(ms_func):
    """
    Feature: Testing "Loss" function with vector inputs
    Description: Evaluate the "Loss" function with vector inputs
    and compare the result of the evaluation methods.
    Expectation: The loss calculated from both methods should match.
    """
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_increame_update])
def test_metrics_loss_increame_update(ms_func):
    """
    Feature: Testing "Loss" function with incremental updates
    Description: Evaluate the "Loss" function with inputs that get incrementally updated
    and compare the result of the evaluation methods.
    Expectation: The loss calculated from both methods should match.
    """
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))

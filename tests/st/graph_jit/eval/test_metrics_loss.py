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
    '''
    TEST SUMMARY: Evaluate the "Loss" function. 
    Inputs: tensor
    Outputs: Loss metrics

    Test Steps:
    1. Instantiate a Loss() object.
    2. Update the internal evaluation results.
    3. Calculate the loss metrics using the "eval" method.
    4. Calculate the loss metrics without updating.

    Expected Result:
    - The calculated loss should match the predicted loss.

    '''
    ms_func()


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_list])
def test_metrics_loss_input_list(ms_func):
    '''
    TEST SUMMARY: Evaluate the "Loss" function. 
    Inputs: list
    Outputs: Loss metrics

    Test Steps:
    1. Instantiate a Loss() object.
    2. Update the internal evaluation results.
    3. Calculate the loss metrics using the "eval" method.
    4. Calculate the loss metrics without updating.

    Expected Result:
    - The calculated loss should match the predicted loss.
    '''
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_array])
def test_metrics_loss_input_array(ms_func):
    '''
    TEST SUMMARY: Evaluate the "Loss" function. 
    Inputs: ndarray
    Outputs: Loss metrics

    Test Steps:
    1. Instantiate a Loss() object.
    2. Update the internal evaluation results.
    3. Calculate the loss metrics using the "eval" method.
    4. Calculate the loss metrics without updating.

    Expected Result:
    - The calculated loss should match the predicted loss.
    '''
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_vector])
def test_metrics_loss_input_vector(ms_func):
    '''
    TEST SUMMARY: Evaluate the "Loss" function. 
    Inputs: vector
    Outputs: Loss metrics

    Test Steps:
    1. Instantiate a Loss() object.
    2. Update the internal evaluation results.
    3. Calculate the loss metrics using the "eval" method.
    4. Calculate the loss metrics without updating.

    Expected Result:
    - The calculated loss should match the predicted loss.
    '''
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_increame_update])
def test_metrics_loss_increame_update(ms_func):
    '''
    TEST SUMMARY: Evaluation of the "Loss" function with incremental update counts. 
    Inputs: tensor
    Outputs: Loss metrics

    Test Steps:
    1. Instantiate a Loss() object.
    2. Update the internal evaluation results.
    3. Calculate the loss metrics using the "eval" method.
    4. Calculate the loss metrics without any further updates.

    Expected Result:
    - The calculated loss should match the expected loss.
    '''
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))

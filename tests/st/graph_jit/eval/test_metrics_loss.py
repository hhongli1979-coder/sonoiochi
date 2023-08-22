import numpy as np
import pytest
from mindspore.train.metrics import Loss
from mindspore import Tensor, jit


def match_array(actual, expected, error=0, err_msg=''):

    if isinstance(actual, int):
        actual = np.asarray(actual)

    if isinstance(actual, Tensor):
        actual = actual.asnumpy()

    if isinstance(expected, (int, tuple)):
        expected = np.asarray(expected)

    if isinstance(expected, Tensor):
        expected = expected.asnumpy()

    if error > 0:
        np.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        np.testing.assert_equal(actual, expected, err_msg=err_msg)


@jit(mode="PIJit")
def metrics_loss_input_tensor():
    inputs = np.array([0.1, 0.2, 0.3, 0.4])
    loss = Loss()
    loss.clear()
    for k in range(len(inputs)):
        loss.update(Tensor(inputs[k]))
    result1 = loss.eval()
    result2 = loss(inputs)
    return result1, result2


@jit(mode="PIJit")
def metrics_loss_input_list():
    inputs = np.array([0.1, 0.2, 0.3, 0.4])
    loss = Loss()
    loss.clear()
    for k in range(len(inputs)):
        loss.update(Tensor([inputs[k]]))
    result1 = loss.eval()
    result2 = loss(inputs)
    return result1, result2


@jit(mode="PIJit")
def metrics_loss_input_array():
    inputs = np.array([0.5, 0.5])
    loss = Loss()
    loss.clear()
    for k in range(len(inputs)):
        loss.update(np.array(inputs[k]))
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
    TEST_SUMMARY: Loss评估函数，输入tensor数据类型，输出loss的均值
    Test Steps:
    1. 创建Loss()实例
    2. 调用update更新内部评估结果
    3. 调用eval计算loss平均值
    4. 直接计算loss平均值，不调用update
    Expected Result:
    1. 计算值与预期值相等
    '''
    ms_func()


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_loss_input_list])
def test_metrics_loss_input_list(ms_func):
    '''
    TEST_SUMMARY: Loss评估函数，输入list数据类型，输出loss的均值
    Test Steps:
    1. 创建Loss()实例
    2. 调用update更新内部评估结果
    3. 调用eval计算loss平均值
    4. 直接计算loss平均值，不调用update
    Expected Result:
    1. 计算值与预期值相等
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
    TEST_SUMMARY: Loss评估函数，输入ndarray数据类型，输出loss的均值
    Test Steps:
    1. 创建Loss()实例
    2. 调用update更新内部评估结果
    3. 调用eval计算loss平均值
    4. 直接计算loss平均值，不调用update
    Expected Result:
    1. 计算值与预期值相等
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
    TEST_SUMMARY: Loss评估函数，输入vector数据类型，输出loss的均值
    Test Steps:
    1. 创建Loss()实例
    2. 调用update更新内部评估结果
    3. 调用eval计算loss平均值
    4. 直接计算loss平均值，不调用update
    Expected Result:
    1. 计算值与预期值相等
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
    TEST_SUMMARY: Loss评估函数, 增量更新，多次update，输出loss的均值
    Test Steps:
    1. 创建Loss()实例
    2. 调用update更新内部评估结果
    3. 调用eval计算loss平均值
    4. 直接计算loss平均值，不调用update
    Expected Result:
    1. 计算值与预期值相等
    '''
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))

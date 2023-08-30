import numpy as onp
import pytest
import mindspore as ms
from mindspore import Tensor, jit, nn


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
def accuracy_set_indexes2():
    x = Tensor(onp.array([[0.2, 0.5], [0.3, 0.1], [0.9, 0.6]]), ms.float32)
    y = Tensor(onp.array([1, 0, 1]), ms.float32)
    metric = nn.Accuracy('classification')
    metric.clear()
    metric.update(x, y)
    accuracy = metric.eval()

    metric1 = nn.Accuracy('classification').set_indexes([1, 0])
    metric1.clear()
    metric1.update(y, x)
    accuracy1 = metric1.eval()
    return accuracy, accuracy1


@jit(mode="PIJit")
def accuracy_set_indexes4():
    x = Tensor(onp.array([[0.2, 0.5], [0.3, 0.1], [0.9, 0.6]]), ms.float32)
    y = Tensor(onp.array([1, 0, 1]), ms.float32)
    x1 = Tensor(onp.array([[0.2, 0.3], [0.3, 0.1]]), ms.float32)
    y1 = Tensor(onp.array([1, 0]), ms.float32)
    metric = nn.Accuracy('classification')
    metric.clear()
    metric.update(x, y)
    accuracy = metric.eval()

    metric1 = nn.Accuracy('classification').set_indexes([1, 3])
    metric1.clear()
    metric1.update(x1, x, y1, y)
    accuracy1 = metric1.eval()
    return accuracy, accuracy1


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [accuracy_set_indexes2])
def test_accuracy_set_indexes2(ms_func):
    '''
    Description: Test for reranging inputs according to the index when calling self.update().
    Expectation: Should return accuracies that match for the number of inputs being 2.
    '''
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [accuracy_set_indexes4])
def test_accuracy_set_indexes4(ms_func):
    '''
    Description: Test for reranging inputs according to the index when calling self.update().
    Expectation: Should return accuracies that match for the number of inputs being 4.
    '''
    res1, res2 = ms_func()
    match_array(res1, res2, error=6, err_msg=str("res match error"))

import math
import numpy as onp
import pytest
from mindspore import Tensor, jit
from mindspore.train.metrics import ROC, auc
from sklearn import metrics


@jit(mode="PIJit")
def auc_default():
    x = Tensor(onp.array([[3, 0, 1], [1, 3, 0], [1, 0, 2]]))
    y = Tensor(onp.array([[0, 2, 1], [1, 2, 1], [0, 0, 1]]))
    metric = ROC(pos_label=1)
    metric.clear()
    metric.update(x, y)
    res_list = metric.eval()
    res_mindspore = auc(res_list[0], res_list[1])
    res_sklearn = metrics.auc(res_list[0], res_list[1])

    assert math.isclose(res_mindspore, res_sklearn, abs_tol=0.001)


@jit(mode="PIJit")
def auc_reorder_true():
    x = Tensor(onp.array([[3, 0, 1], [1, 3, 0], [1, 0, 2]]))
    y = Tensor(onp.array([[0, 2, 1], [1, 2, 1], [0, 0, 1]]))
    metric = ROC(pos_label=1)
    metric.clear()
    metric.update(x, y)
    res_list = metric.eval()
    res_mindspore = auc(res_list[0], res_list[1], reorder=True)
    res_sklearn = metrics.auc(res_list[0], res_list[1])

    assert math.isclose(res_mindspore, res_sklearn, abs_tol=0.001)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [auc_default])
def test_auc_default(ms_func):
    '''
    TEST_SUMMARY: Calculate the accuracy of "Auc" with all default initialization parameters.
    Test Steps:
    1. Calculate the ROC curve.
    2. Compute the MindSpore AUC result.
    3. Compute the sklearn AUC result.
    Expected Result:
    - The difference between the MindSpore and sklearn results is within an acceptable range.
    '''
    ms_func()


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [auc_reorder_true])
def test_auc_reorder_true(ms_func):
    '''
    TEST_SUMMARY: Calculate the accuracy of "Auc" with the parameter: reorder set to True.
    Test Steps:
    1. Calculate the ROC curve.
    2. Compute the MindSpore AUC result.
    3. Compute the sklearn AUC result.
    Expected Result:
    - The difference between the MindSpore and sklearn results is within an acceptable range.
    '''
    ms_func()

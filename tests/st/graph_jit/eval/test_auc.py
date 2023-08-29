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
    """
    Feature:
        Testing AUC Calculation with Default Settings

    Description:
        This test calculates the AUC with all default initialization parameters
        using MindSpore and scikit-learn libraries.

    Expectation:
        The difference between MindSpore and scikit-learn results
        should be within an acceptable range.
    """
    ms_func()


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [auc_reorder_true])
def test_auc_reorder_true(ms_func):
    """
    Feature:
        Testing AUC Calculation with Reorder Set to True

    Description:
        This test calculates the AUC with the reorder parameter set to True
        using MindSpore and scikit-learn libraries.

    Expectation:
        The difference between MindSpore and scikit-learn results
        should be within an acceptable range.
    """
    ms_func()

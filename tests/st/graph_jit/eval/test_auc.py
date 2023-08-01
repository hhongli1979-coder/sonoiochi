import math
import numpy as np
import pytest
from mindspore import Tensor, jit, GraphJit
from mindspore.train.metrics import ROC
from mindspore.train.metrics import auc
from sklearn import metrics

@GraphJit
def auc_default():
    x = Tensor(np.array([[3, 0, 1], [1, 3, 0], [1, 0, 2]]))
    y = Tensor(np.array([[0, 2, 1], [1, 2, 1], [0, 0, 1]]))
    metric = ROC(pos_label=1)
    metric.clear()
    metric.update(x, y)
    res_list = metric.eval()
    res_mindspore = auc(res_list[0], res_list[1])
    res_sklearn = metrics.auc(res_list[0], res_list[1])

    assert math.isclose(res_mindspore, res_sklearn, abs_tol=0.001)
    
@GraphJit
def auc_reorder_true():
    x = Tensor(np.array([[3, 0, 1], [1, 3, 0], [1, 0, 2]]))
    y = Tensor(np.array([[0, 2, 1], [1, 2, 1], [0, 0, 1]]))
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
    TEST_SUMMARY: 计算"Auc"的正确率,初始化入参全部为默认值
    Test Steps:
    1. 计算roc曲线
    2. 计算mindspore auc结果
    3. 计算sklearn auc结果
    Expected Result:
    1. mindspore和sklearn计算结果误差在允许范围内
    '''
    ms_func()

@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [auc_reorder_true])
def test_auc_reorder_true(ms_func):
    '''
    TEST_SUMMARY: 计算"Auc"的正确率,入参：reorder的值为：True
    Test Steps:
    1. 计算roc曲线
    2. 计算mindspore auc结果
    3. 计算sklearn auc结果
    Expected Result:
    1. mindspore和sklearn计算结果误差在允许范围内
    '''
    ms_func()
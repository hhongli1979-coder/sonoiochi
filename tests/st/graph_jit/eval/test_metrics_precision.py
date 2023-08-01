import torch
import torch.utils.data
import numpy as np
import pytest
from ignite import metrics
from mindspore.train.metrics import Precision
from mindspore import Tensor, jit, GraphJit

@GraphJit
def metrics_precision_tensor_default():
    x = np.array([[0.2, 0.5], [0.3, 0.1], [0.9, 0.6]])
    y = np.array([1, 0, 1])
    me_pre = Precision()
    me_pre.clear()
    me_pre.update(x, y)
    out = me_pre.eval()
    out1 = me_pre(x, y)

    pt_pre = metrics.Precision()
    x1 = torch.Tensor(x)
    y1 = torch.Tensor(y).long()
    pt_pre.update((x1, y1))
    out2 = pt_pre.compute().numpy()
    assert (out == out2).all()
    assert (out1 == out2).all()

@GraphJit
def metrics_precision_tensor_classification():
    x = np.array([[0.1, 0.3, 0.4, 0.2, 0.5, 0.7],
                [0.5, 0.7, 0.3, 0.2, 0.5, 0.5],
                [0.5, 0.1, 0.2, 0.5, 0.4, 0.23]])
    y = np.array([5, 0, 1])
    me_pre = Precision('classification')
    me_pre.clear()
    me_pre.update(Tensor(x), Tensor(y))
    out = me_pre.eval()
    out1 = me_pre(x, y)

    pt_pre = metrics.Precision()
    x1 = torch.Tensor(x)
    y1 = torch.Tensor(y).long()
    pt_pre.update((x1, y1))
    out2 = pt_pre.compute().numpy()
    assert (out == out2).all()
    assert (out1 == out2).all()

@GraphJit
def metrics_precision_tensor_classification_true():
    x = np.array([[0.1, 0.3, 0.4, 0.2, 0.5, 0.61],
                  [0.5, 0.7, 0.3, 0.2, 0.5, 0.5],
                  [0.5, 0.1, 0.2, 0.5, 0.4, 0.23]])
    y = np.array([5, 1, 1])
    me_pre = Precision('classification')
    me_pre.clear()
    me_pre.update(Tensor(x), Tensor(y))
    out = me_pre.eval(True)

    pt_pre = metrics.Precision(average=True)
    x1 = torch.Tensor(x)
    y1 = torch.Tensor(y).long()
    pt_pre.update((x1, y1))
    out2 = pt_pre.compute()
    assert (out == out2).all()

@pytest.mark.level2
@pytest.mark.pytorch
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_precision_tensor_default])
def test_metrics_precision_tensor_default(ms_func):
    '''
    Expected Result:
    1. mindspore计算结果与pytorch相同
    '''
    '''
    TEST_SUMMARY: 计算precision正确率,输入是tensor,用默认值Precision()，对标pytorch
    '''
    ms_func()

@pytest.mark.level2
@pytest.mark.pytorch
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_precision_tensor_classification])
def test_metrics_precision_tensor_classification(ms_func):
    '''
    Expected Result:
    1. mindspore计算结果与pytorch相同
    '''
    '''
    TEST_SUMMARY: 计算precision正确率,输入是tensor,用Precision（"classification"),对标pytorch
    '''
    ms_func()

@pytest.mark.level2
@pytest.mark.pytorch
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [metrics_precision_tensor_classification_true])
def test_metrics_precision_tensor_classification_true(ms_func):
    '''
    Expected Result:
    1. mindspore计算结果与pytorch相同
    '''
    '''
    TEST_SUMMARY: 计算precision正确率,输入是tensor,用Precision（"classification"),对标pytorch
    '''
    ms_func()

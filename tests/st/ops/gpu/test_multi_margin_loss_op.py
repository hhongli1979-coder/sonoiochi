import mindspore
import pytest
import numpy as np
from mindspore import Tensor
from mindspore.ops import operations as ops
import mindspore.context as context
context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_margin_loss_fp32():
    x = Tensor(np.ones(shape=[3, 3]), mindspore.float32)
    target = Tensor(np.array([1, 2, 1]), mindspore.int64)
    weight = Tensor(np.array([1, 2, 3]), mindspore.float32)
    loss = ops.MultiMarginLoss(p=1, margin = 1.0, reduction = 'none')
    output = loss(x, target, weight)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_margin_loss_fp64():
    x = Tensor(np.array([[12, 2, 13],[22, 2, 1],[3, 2, 1]]), mindspore.float64)
    target = Tensor(np.array([1, 2, 1]), mindspore.int64)
    weight = Tensor(np.array([1, 2, 3]), mindspore.float64)
    loss = ops.MultiMarginLoss(p=1, margin = 1.0, reduction = 'mean')
    output = loss(x, target, weight)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_margin_loss_fp16():
    x = Tensor(np.array([[0.1, 0.2, 0.4, 0.8], [0.2, 0.3, 0.5, 0.9], [0.5, 0.3, 0.3, 0.2]]), mindspore.float16)
    target = Tensor(np.array([1, 2, 1]), mindspore.int64)
    weight = Tensor(np.array([1, 1, 1, 1]), mindspore.float16)
    loss = ops.MultiMarginLoss(p=1, margin = 1.0, reduction = 'sum')
    output = loss(x, target, weight)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_margin_loss_2_input__fp32():
    x = Tensor(np.ones(shape=[3, 3]), mindspore.float32)
    target = Tensor(np.array([1, 2, 1]), mindspore.int64)
    loss = ops.MultiMarginLoss(p=1, margin = 1.0, reduction = 'none')
    output = loss(x, target)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_margin_loss_2_input__fp64():
    x = Tensor(np.array([[12, 2, 13],[22, 2, 1],[3, 2, 1]]), mindspore.float64)
    target = Tensor(np.array([1, 2, 1]), mindspore.int64)
    loss = ops.MultiMarginLoss(p=1, margin = 1.0, reduction = 'mean')
    output = loss(x, target)

@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_multi_margin_loss_2_input_fp16():
    x = Tensor(np.array([[0.1, 0.2, 0.4, 0.8], [0.2, 0.3, 0.5, 0.9], [0.5, 0.3, 0.3, 0.2]]), mindspore.float16)
    target = Tensor(np.array([1, 2, 1]), mindspore.int64)
    loss = ops.MultiMarginLoss(p=1, margin = 1.0, reduction = 'sum')
    output = loss(x, target)



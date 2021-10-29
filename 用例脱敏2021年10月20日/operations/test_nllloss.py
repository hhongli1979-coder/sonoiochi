from ..share.ops.primitive.nllloss_ops import NLLLossFactory
from ..share.meta import AnyNetFactory
import numpy as np
from mindspore import Tensor
import pytest
from ..share.ops.primitive.nllloss_ops import NLLLoss

'''
TEST_SUMMARY:NLLLoss算子正向测试 input is defualt
'''


def test_nllloss_input_defualt():
    fact = NLLLossFactory((3, 4), (3,), (4,), reduction="mean")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:NLLLoss算子正向测试 reduction="none"
'''


def test_nllloss_reduction_none():
    fact = NLLLossFactory((3, 4), (3,), (4,), reduction="none")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:NLLLoss算子正向测试 reduction = "sum"
'''


def test_nllloss_reduction_sum():
    fact = NLLLossFactory((3, 4), (3,), (4,), reduction="sum")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:NLLLoss算子正向测试 input and weight dtype is fp16, reduction="mean"
'''


def test_nllloss_input_weight_dtype_fp16():
    fact = NLLLossFactory((3, 4), (3,), (4,), reduction="mean", dtype=np.float16, dtype3=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:NLLLoss算子正向测试 input dtype is fp16,weight dtype is fp32
'''


def test_nllloss_input_weight_dtype_diff():
    fact = NLLLossFactory((3, 4), (3,), (4,), dtype=np.float16, dtype3=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:NLLLoss算子正向测试 input is 3d
'''


def test_nllloss_input_3d():
    fact = NLLLossFactory((3, 4, 5), (3,), (4,))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 input is 1d
'''


def test_nllloss_input_1d():
    fact = NLLLossFactory((3,), (3,), (4,))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 input dtype is error
'''


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.int64, np.bool_, np.int32, np.float64])
def test_nllloss_input_dtype_error(dtype):
    fact = NLLLossFactory((3, 4), (3,), (4,), dtype=dtype)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 target dtype error
'''


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint16, np.int64, np.float16, np.bool_])
def test_nllloss_target_error(dtype):
    fact = NLLLossFactory((3, 4), (3,), (4,), dtype2=dtype)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 weight dtype is error
'''


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.int64, np.bool_, np.int32, np.float64])
def test_nllloss_weight_dtype_error(dtype):
    fact = NLLLossFactory((3, 4), (3,), (4,), dtype3=dtype)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 reduction is error
'''


@pytest.mark.parametrize("reduction", [1, "qqq", 1.0, (1, 2), True])
def test_nllloss_reduction_error(reduction):
    fact = NLLLossFactory((3, 4), (3,), (4,), reduction=reduction)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 target shape is error
'''


def test_nllloss_target_shape_error():
    fact = NLLLossFactory((3, 4), (3, 6), (4,))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 weight shape is error
'''


def test_nllloss_weight_shape_error():
    fact = NLLLossFactory((3, 4), (3,), (4, 7))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 target shape is different from input shape
'''


def test_nllloss_target_shape_diff_input():
    fact = NLLLossFactory((3, 4), (5,), (4,))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 weight shape is different from input shape
'''


def test_nllloss_weight_shape_diff_input():
    fact = NLLLossFactory((3, 4), (3,), (7,))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:NLLLoss算子正向测试 input is error
'''


@pytest.mark.parametrize("inputs", [[1, 2], 3, Tensor(3), (1, 2)])
def test_nllloss_input_type_error(inputs):
    input_ms = inputs
    target = Tensor(np.random.randn(1).astype(np.int32))
    weight = Tensor(np.random.randn(2).astype(np.float32))
    net = NLLLoss(reduction="mean")
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_ms, target, weight)


'''
TEST_SUMMARY:NLLLoss算子正向测试 target is error
'''


@pytest.mark.parametrize("target", [[1, 2], 3, Tensor(3), (1, 2)])
def test_nllloss_target_type_error(target):
    input_ms = Tensor(np.random.randn(1, 2).astype(np.float32))
    target = target
    weight = Tensor(np.random.randn(2).astype(np.float32))
    net = NLLLoss(reduction="mean")
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_ms, target, weight)


'''
TEST_SUMMARY:NLLLoss算子正向测试 weight is error
'''


@pytest.mark.parametrize("weight", [[1, 2], 3, Tensor(3), (1, 2)])
def test_nllloss_weight_type_error(weight):
    input_ms = Tensor(np.random.randn(1, 2).astype(np.float32))
    target = Tensor(np.random.randn(1).astype(np.int32))
    weight = weight
    net = NLLLoss(reduction="mean")
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_ms, target, weight)

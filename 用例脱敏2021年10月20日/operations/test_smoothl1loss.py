from ..share.ops.nn.smoothl1loss_ops import SmoothL1LossFactory
from ..share.meta import AnyNetFactory
from ..share.ops.nn.smoothl1loss_ops import SmoothL1Loss
from mindspore import Tensor
import numpy as np
import pytest

'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(245520, 4), target_shape=(245520, 4), dtype=np.float16)
'''


# 忽略 GPU 环境
def test_smoothl1loss_input_245520x4():
    fact = SmoothL1LossFactory(predict_shape=(245520, 4), target_shape=(245520, 4),
                               dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(1024, 81, 4), target_shape=(1024, 81, 4), dtype=np.float16)
'''


# 忽略 GPU 环境
def test_smoothl1loss_input_1024x81x4():
    fact = SmoothL1LossFactory(predict_shape=(1024, 81, 4), target_shape=(1024, 81, 4),
                               dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(8, 8732, 4), target_shape=(8, 8732, 4), dtype=np.float32)
'''


def test_smoothl1loss_input_8x8732x4():
    fact = SmoothL1LossFactory(predict_shape=(8, 8732, 4), target_shape=(8, 8732, 4))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(0, 8732, 6), target_shape=(0, 8732, 6), dtype=np.float32)
'''


# 忽略 Ascend CPU GPU 环境
def test_smoothl1loss_input_target_empty():
    fact = SmoothL1LossFactory(predict_shape=(0, 8732, 6), target_shape=(0, 8732, 6))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(8, 87, 4), target_shape=(5, 87, 4), dtype=np.float32)
'''


def test_smoothl1loss_input_diff_len():
    predict = np.abs(np.random.randn(8, 87, 4).astype(np.float32))
    target = np.abs(np.random.randn(5, 87, 4).astype(np.float32))
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(ValueError):
        fact(Tensor(predict), Tensor(target))


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(np.float32)(8, 8732, 4), target_shape=(np.float16)(8, 8732, 4)
'''


def test_smoothl1loss_input_diff_dtype():
    predict = np.abs(np.random.randn(1024, 81, 4).astype(np.float32))
    target = np.abs(np.random.randn(1024, 81, 4).astype(np.float16))
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(predict), Tensor(target))


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_list, target_shape=(np.float16)(8, 87, 4)
'''


def test_smoothl1loss_predict_list():
    predict = [8, 8732, 4]
    target = np.abs(np.random.randn(8, 87, 4).astype(np.float32))
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(predict, Tensor(target))


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_bool, target_shape=(np.float16)(8, 87, 4)
'''


def test_smoothl1loss_predict_bool():
    predict = True
    target = np.abs(np.random.randn(8, 87, 4).astype(np.float32))
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(predict, Tensor(target))


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_int, target_shape=(np.float16)(8, 87, 4)
'''


def test_smoothl1loss_predict_int():
    predict = 1
    target = np.abs(np.random.randn(8, 87, 4).astype(np.float32))
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(predict, Tensor(target))


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(np.float32)(8, 87, 4), target_list
'''


def test_smoothl1loss_target_list():
    predict = np.abs(np.random.randn(8, 87, 4).astype(np.float32))
    target = [8, 87, 4]
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(predict), target)


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(np.float32)(8, 87, 4), target_int
'''


def test_smoothl1loss_target_int():
    predict = np.abs(np.random.randn(8, 87, 4).astype(np.float32))
    target = 1
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(predict), target)


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape=(np.float32)(8, 87, 4), target_bool
'''


def test_smoothl1loss_target_bool():
    predict = np.abs(np.random.randn(8, 87, 4).astype(np.float32))
    target = False
    net = SmoothL1Loss()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(predict), target)


'''
TEST_SUMMARY:smoothl1loss算子测试，predict_shape, target_shape=1D,4-7D, dtype=np.float32,np.float16)
'''


# 忽略 GPU 环境
def test_smoothl1loss_input_1d_4_7d_dtype_not_same():
    fact = SmoothL1LossFactory(predict_shape=(8,), target_shape=(8,), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SmoothL1LossFactory(predict_shape=(8, 5, 4, 3), target_shape=(8, 5, 4, 3),
                               dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SmoothL1LossFactory(predict_shape=(8, 3, 5, 7, 1), target_shape=(8, 3, 5, 7, 1),
                               dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SmoothL1LossFactory(predict_shape=(8, 2, 5, 4, 1, 3), target_shape=(8, 2, 5, 4, 1, 3),
                               dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SmoothL1LossFactory(predict_shape=(8, 2, 2, 5, 3, 1, 4),
                               target_shape=(8, 2, 2, 5, 3, 1, 4), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:smoothl1loss算子测试，beta= 3.0
只有beta=1.0时值和pytorch对标
'''


def test_smoothl1loss_beta():
    fact = SmoothL1LossFactory(predict_shape=(8, 3), target_shape=(8, 3), beta=3.0)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:smoothl1loss算子测试，beta= [int(1), True, "123"]
'''


@pytest.mark.parametrize("beta", [int(1), True, "123"])
def test_smoothl1loss_beta_int_bool_str(beta):
    fact = SmoothL1LossFactory(predict_shape=(8, 3), target_shape=(8, 3), beta=beta)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

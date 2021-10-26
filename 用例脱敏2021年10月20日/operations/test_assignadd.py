from ..share.ops.primitive.assignadd_ops import AssignAddFactory
from ..share.utils import allclose_nparray
import numpy as np
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY:AssignAdd算子正反向测试,input_shape = (6,)
'''


def test_assignadd_input_6():
    input_shape = (6,)
    fact = AssignAddFactory(input_shape=input_shape)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:AssignAdd算子正反向测试,input_shape = (1, 2, 3, 4),dtype=np.float16
'''


def test_assignadd_input_1_2_3_4_fp16():
    input_shape = (1, 2, 3, 4)
    fact = AssignAddFactory(input_shape=input_shape, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:AssignAdd算子正反向测试,input_shape = (66, 102, 1024),dtype=np.int32
'''


def test_assignadd_input_66_102_1024_int32():
    input_shape = (66, 102, 1024)
    fact = AssignAddFactory(input_shape=input_shape, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:AssignAdd算子正反向测试,input_shape = [66, 102]
'''


def test_assignadd_input_66_102_is_list():
    input_shape = [66, 102]
    fact = AssignAddFactory(input_shape=input_shape)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:AssignAdd算子正反向测试,input_shape = (1, 2, 3, 4, 5),dtype=np.float16
'''


def test_assignadd_input_1_2_3_4_5_fp16():
    input_shape = (1, 2, 3, 4, 5)
    fact = AssignAddFactory(input_shape=input_shape, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:AssignAdd算子测试,input_shape = {66, 102}
'''


def test_assignadd_input_66_102_is_dict():
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        AssignAddFactory(input_shape={66, 102})


'''
TEST_SUMMARY:AssignAdd算子测试,input_shape = {66, 102},dtype=np.int16
'''


def test_assignadd_input_66_102_int16():
    input_shape = (66, 102)
    fact = AssignAddFactory(input_shape=input_shape, dtype=np.int16)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:AssignAdd算子测试,input_shape=(6,),dtype=np.float32
'''


# 忽略 PyNative 模式
def test_assignadd_variable_type_error():
    input_shape = (6,)
    inputdata_init = Tensor(np.random.randn(*input_shape).astype(dtype=np.float32))
    fact = AssignAddFactory(input_shape=input_shape)
    fact.inputdata_init = inputdata_init
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:AssignAdd算子测试,input_shape=(4, 4),dtype=np.int64
'''


# 忽略 Ascend 环境
def test_assignadd_input_4_4_int64():
    input_shape = (4, 4)
    fact = AssignAddFactory(input_shape=input_shape, dtype=np.int64)
    ms_out = fact.forward_mindspore_impl()
    assert ms_out.dtype == np.int64
    std_out = fact.forward_tensorflow_impl()
    allclose_nparray(std_out, ms_out, 0.001, 0.001)

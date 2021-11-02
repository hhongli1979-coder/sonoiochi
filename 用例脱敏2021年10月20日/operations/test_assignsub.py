from ..share.ops.primitive.assignsub_ops import AssignSubFactory
import numpy as np
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY:AssignSub基本测试用例
'''


def test_assignsub_input_6():
    input_shape = (6,)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.uint8)
    fact.forward_cmp()


'''
TEST_SUMMARY: AssignSub input 4D, dtype fp16
'''


def test_assignsub_input_1_2_3_4_fp16():
    input_shape = (1, 2, 3, 4)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: AssignSub input 3D dtype int32
'''


def test_assignsub_input_66_102_1024_int32():
    input_shape = (66, 102, 1024)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY: AssignSub input is a list 2D
'''


def test_assignsub_input_66_102_is_list():
    input_shape = [66, 102]
    fact = AssignSubFactory(input_shape=input_shape)
    fact.forward_cmp()


'''
TEST_SUMMARY: AssignSub input 5D dtype fp16
'''


def test_assignsub_input_1_2_3_4_5_fp16():
    input_shape = (1, 2, 3, 4, 5)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY: AssignSub input 6D dtype int8
'''


def test_assignsub_input_6d_dtype_int8():
    input_shape = (1, 2, 3, 4, 5, 4)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY: AssignSub input 7D dtype float
'''


def test_assignsub_input_7d_dtype_float():
    input_shape = (1, 2, 3, 4, 5, 4, 3)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:AssignSub异常测试用例, dtype : int16
'''


def test_assignsub_input_66_102_int16():
    input_shape = (66, 102)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.int16)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: AssignSub异常测试用例, variable : Tensor(not Parameter)
'''


# 忽略 PyNative 模式
def test_assignsub_variable_type_error():
    input_shape = (6,)
    inputdata_init = Tensor(np.random.randn(*input_shape).astype(dtype=np.float32))
    fact = AssignSubFactory(input_shape=input_shape)
    fact.inputdata_init = inputdata_init
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: AssignSub input 3D dtype int64
'''


def test_assignsub_input_66_102_1024_int64():
    input_shape = (66, 102, 1024)
    fact = AssignSubFactory(input_shape=input_shape, dtype=np.int64)
    fact.forward_cmp()

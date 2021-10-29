import numpy as np
from mindspore import Tensor
from ..share.ops.primitive import ApplyAdagradFactory
import pytest

'''
TEST_SUMMARY:var_shape=(2,3), accum_shape=(2,3), grad_shape=(2,3),
index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32,dtype2=np.float32,
dtype3=np.float32, dtype4=np.int32
'''


# 忽略 python3.8 环境
def test_applyadagrad_input_2d_f32():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    fact.loss = 0.005
    fact.forward_cmp()


'''
TEST_SUMMARY:var_shape=(2,3), accum_shape=(2,3), grad_shape=(2,3),
             index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32, dtype2=np.float32,
            dtype3=np.float32, dtype4=np.int32
'''


# 忽略 python3.8 环境
def test_applyadagrad_input_2d_f16():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float16,
                               dtype2=np.float16, dtype3=np.float16,
                               dtype4=np.float16)
    fact.loss = 0.005
    fact.forward_cmp()


'''
TEST_SUMMARY:applyadagrad, dtype3 can cast to float32,now with float16.
'''


def test_applyadagrad_input_dtype3_float16():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float16,
                               dtype4=np.float32)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, dtype4 can cast to float32,now with float16.
'''


def test_applyadagrad_input_dtype4_float16():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float16)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, dtype34 can cast to float32,now with int8.
'''


def test_applyadagrad_input_dtype34_int8():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float16,
                               dtype4=np.float16)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:var_shape=(16,100), accum_shape=(16,100), grad_shape=(16,100),
             index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32, dtype2=np.float32,
             dtype3=np.float32
'''


# 忽略 python3.8 环境
def test_applyadagrad_input_large():
    fact = ApplyAdagradFactory(var_shape=(16, 100), accum_shape=(16, 100),
                               grad_shape=(16, 100), lr=0.01,
                               update_slots=False, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    fact.loss = 0.01
    fact.forward_cmp()


'''
TEST_SUMMARY:var_shape=(2,3), accum_shape=(2,3), grad_shape=(2,3),lr=0.01,
update_slots=True,dtype1=np.float32, dtype2=np.float32,
             dtype3=np.float32
'''


# 忽略 python3.8 环境
def test_applyadagrad_input_update_slots_false():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=False, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    fact.loss = 0.01
    fact.forward_cmp()


'''
TEST_SUMMARY:var_shape=(3,3), accum_shape=(3,3), grad_shape=(2,3),
             index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32, dtype2=np.float32,
             dtype3=np.float32, dtype4=np.int32
'''


def test_applyadagrad_exception_input_2d_grad_less_var():
    fact = ApplyAdagradFactory(var_shape=(3, 3), accum_shape=(3, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "For 'ApplyAdagrad', the 'grad shape' should be = var shape" in str(err.value)


'''
TEST_SUMMARY:var_shape=(2,3,4), accum_shape=(2,3,4), grad_shape=(2,3,4),
             index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32, dtype2=np.float32,
             dtype3=np.float32, 
'''


def test_applyadagrad_exception_input_3d_grad_less_var():
    fact = ApplyAdagradFactory(var_shape=(2, 3, 4), accum_shape=(2, 3, 4),
                               grad_shape=(1, 3, 4), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, accum_shape should = var_shape, but accum_notequal_var.
'''


def test_applyadagrad_input_exception_accum_notequal_var():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(3, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "For 'ApplyAdagrad', the 'accum shape' should be = var shape" in str(err.value)


'''
TEST_SUMMARY:applyadagrad,  grad_shape should <= var_shape, but grad_greater_var.
indices should <= grad[0], but indices_greater_grad.
'''


def test_applyadagrad_input_exception_grad_greater_var():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(5, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, learning_rate type should float,but ["1", 1, 
(0.1,), [0.1],Tensor(2),None].
'''


@pytest.mark.parametrize("learning_rate", ["1", 1, (0.1,), [0.1], None, Tensor(2)])
def test_applyadagrad_input_exception_lr_type(learning_rate):
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=learning_rate,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32, flag=True)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:[HAVE ISSUE TICKET]applyadagrad, learning_rate value should positive,but [0.0, np.inf].
'''


# 忽略 python3.8 环境
@pytest.mark.parametrize("learning_rate", [0.0, np.inf])
def test_applyadagrad_input_exception_lr_value(learning_rate):
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=learning_rate,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32, flag=True)
    fact.forward_cmp()


'''
TEST_SUMMARY:applyadagrad, update_slots type should bool,but ["true",None, 0, (1,), [-1], Tensor(5)].
'''


@pytest.mark.parametrize("update_slots", ["true", None, 0, (1,), [-1], Tensor(5)])
def test_applyadagrad_input_exception_use_locking_type(update_slots):
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=update_slots, dtype1=np.float32,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, dtype1 should float32,but float16.
'''


def test_applyadagrad_input_exception_dtype1_float16():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float16,
                               dtype2=np.float32, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, dtype2 should float32,but float16.
'''


def test_applyadagrad_input_exception_dtype2_float16():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float32,
                               dtype2=np.float16, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, dtype12 can not cast to f32-f16,.but f16.
'''


def test_applyadagrad_input_exception_dtype12_float16():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.float16,
                               dtype2=np.float16, dtype3=np.float32,
                               dtype4=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagrad, dtype12 can not cast to f32-i8,.but int8.
'''


def test_applyadagrad_input_exception_dtype12_int8():
    fact = ApplyAdagradFactory(var_shape=(2, 3), accum_shape=(2, 3),
                               grad_shape=(2, 3), lr=0.01,
                               update_slots=True, dtype1=np.int8,
                               dtype2=np.int8, dtype3=np.float32, dtype4=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()

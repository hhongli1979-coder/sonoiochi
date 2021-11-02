import pytest
import numpy as np
from mindspore import Tensor
from ..share.ops.primitive.applyadagradv2_ops import ApplyAdagradV2Factory

'''
TEST_SUMMARY:var_shape=(2,3), accum_shape=(2,3), grad_shape=(2,3),
index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32,
dtype2=np.float32,dtype3=np.float32, dtype4=np.int32
'''


def test_applyadagradv2_input_2d_f32():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    fact.loss = 0.005
    fact.forward_cmp()


'''
TEST_SUMMARY:var_shape=(2,3), accum_shape=(2,3), grad_shape=(2,3),
             index_indices=2, lr=0.01,use_locking=False,dtype1=np.float16, 
             dtype2=np.float16,dtype3=np.float16, dtype4=np.float16
'''


def test_applyadagradv2_input_2d_f16():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float16,
                                 dtype2=np.float16, dtype3=np.float16,
                                 dtype4=np.float16)
    fact.loss = 0.005
    fact.forward_cmp()


'''
TEST_SUMMARY:var_shape=(16,100), accum_shape=(16,100), grad_shape=(16,100),
             index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32, 
             dtype2=np.float32,dtype3=np.float32
'''


def test_applyadagradv2_input_large():
    fact = ApplyAdagradV2Factory(var_shape=(16, 100), accum_shape=(16, 100),
                                 grad_shape=(16, 100), epsilon=1e-6,
                                 lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    fact.loss = 0.01
    fact.forward_cmp()


'''
TEST_SUMMARY:var_shape=(2,3), accum_shape=(2,3), grad_shape=(2,3),
             index_indices=2, lr=0.01,use_locking=True,dtype1=np.float32, dtype2=np.float32,
             dtype3=np.float32, dtype4=np.int32
             DTS单：DTS2020062809099  目前update_slots_false不兼容
'''


def test_applyadagradv2_input_update_slots_false():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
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


def test_applyadagradv2_input_exception_2d_grad_less_var():
    fact = ApplyAdagradV2Factory(var_shape=(3, 3), accum_shape=(3, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "the 'var shape' should be = grad shape" in str(err.value)


'''
TEST_SUMMARY:var_shape=(2,3,4), accum_shape=(2,3,4), grad_shape=(2,3,4),
             index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32, dtype2=np.float32,
             dtype3=np.float32, dtype4=np.int32
'''


def test_applyadagradv2_input_exception_3d_grad_less_var():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3, 4), accum_shape=(2, 3, 4),
                                 grad_shape=(1, 3, 4), epsilon=1e-6,
                                 lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagradv2, accum_shape should = var_shape, but accum_notequal_var.
'''


def test_applyadagradv2_input_exception_accum_notequal_var():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(3, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(ValueError) as err:
        fact.forward_mindspore_impl()
    assert "the 'var shape' should be =" in str(err.value)


'''
TEST_SUMMARY:applyadagradv2,  grad_shape should <= var_shape, but grad_greater_var.
 indices should <= grad[0], but indices_greater_grad.
'''


def test_applyadagradv2_input_exception_grad_greater_var():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(5, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagradv2, epsilon type should float,but ["1", 1, (0.1,), [0.1],Tensor(2),None].
'''


@pytest.mark.parametrize("epsilon", ["1", 1, (0.1,), [0.1], Tensor(2), None])
def test_applyadagradv2_input_exception_epsilon_type(epsilon):
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=epsilon,
                                 lr=0.01, update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagradv2, learning_rate type should float,but ["1", 1, (0.1,), [0.1],Tensor(2),None].
'''


@pytest.mark.parametrize("learning_rate", ["1", 1, (0.1,), [0.1], Tensor(2), None])
def test_applyadagradv2_input_exception_lr_type(learning_rate):
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6,
                                 lr=learning_rate, update_slots=True,
                                 dtype1=np.float32, dtype2=np.float32,
                                 dtype3=np.float32, dtype4=np.float32, flag=True)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:[HAVE ISSUE TICKET]applyadagradv2, learning_rate value should positive,but [0.0, np.inf].
'''


@pytest.mark.parametrize("learning_rate", [0.0, np.inf])
def test_applyadagradv2_input_exception_lr_value(learning_rate):
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6,
                                 lr=learning_rate, update_slots=True,
                                 dtype1=np.float32, dtype2=np.float32,
                                 dtype3=np.float32, dtype4=np.float32, flag=True)
    fact.forward_cmp()


'''
TEST_SUMMARY:sparseapplyftrl, use_locking type should bool,but
["true",None, 0, (1,), [-1], Tensor(5)].
'''


@pytest.mark.parametrize("update_slots", ["true", None, 0, (1,), [-1], Tensor(5)])
def test_applyadagradv2_input_exception_use_locking_type(update_slots):
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=update_slots, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:sparseapplyftrl, dtype1 should float32,but float16.
'''


def test_applyadagradv2_input_exception_dtype1_float16():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float16,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:sparseapplyftrl, dtype2 should float32,but float16.
'''


def test_applyadagradv2_input_exception_dtype2_float16():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float16, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagradv2, dtype should f16-f32,.but int8.
'''


def test_applyadagradv2_input_exception_dtype12_float16():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float16,
                                 dtype2=np.float16, dtype3=np.float32,
                                 dtype4=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:applyadagradv2, dtype should f16-f32,.but int8.
'''


def test_applyadagradv2_input_exception_dtype12_int8():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.int8,
                                 dtype2=np.int8, dtype3=np.float16,
                                 dtype4=np.float16)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()

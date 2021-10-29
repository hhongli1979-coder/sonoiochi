import numpy as np
from mindspore import Tensor
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.scatternonaliasingadd_ops import ScatterNonAliasingAddFactory
from ..share.ops.primitive.scatternonaliasingadd_ops import ScatterNonAliasingAdd
import pytest

'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:]
With: (inputx_shape=(8, ), indices= (4,1), updates_shape=(4,),
input_x_dtype=np.float32,updates_dtype=np.float32)
'''


def test_scatternonaliasingadd_input_1d():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8,), indices=(4, 1), updates_shape=(4,),
                                        input_x_dtype=np.float32,
                                        updates_dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd   updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:]
With: (inputx_shape=(1, ), indices= (1,), updates_shape=(1,), input_x_dtype=np.float32,updates_dtype=np.float32)
'''


def test_scatternonaliasingadd_input_1d_abnormal():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(1,), indices=(1,), updates_shape=(1,),
                                        input_x_dtype=np.float32,
                                        updates_dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
With: (inputx_shape=(128,32),updates_shape=(2,32), indices= (2,1),input_x_dtype=np.float32,updates_dtype=np.float32)
'''


def test_scatternonaliasingadd_input_2d():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(128, 32), updates_shape=(2, 32),
                                        indices=(2, 1),
                                        input_x_dtype=np.float32, updates_dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
With: (inputx_shape=(5,32,64),updates_shape=(2,64), indices= (2,2),input_x_dtype=np.float32,updates_dtype=np.float32)
'''


def test_scatternonaliasingadd_input_3d():
    fact_01 = ScatterNonAliasingAddFactory(inputx_shape=(5, 32, 64), updates_shape=(2, 64),
                                           indices=(2, 2),
                                           input_x_dtype=np.float32, updates_dtype=np.float32)
    fact_01.forward_cmp()
    fact_01.grad_cmp()

    fact_02 = ScatterNonAliasingAddFactory(inputx_shape=(5, 32, 64), updates_shape=(2, 32, 64),
                                           indices=(2, 1),
                                           input_x_dtype=np.float32, updates_dtype=np.float32)
    fact_02.forward_cmp()
    fact_02.grad_cmp()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
With: (inputx_shape=(8,5,32,64),updates_shape=(2,5,32,64), indices= (2,1),input_x_dtype=np.float32,updates_dtype=np.float32)
'''


def test_scatternonaliasingadd_input_4d():
    fact_01 = ScatterNonAliasingAddFactory(inputx_shape=(8, 5, 32, 64),
                                           updates_shape=(2, 5, 32, 64), indices=(2, 1),
                                           input_x_dtype=np.float32, updates_dtype=np.float32)
    fact_01.forward_cmp()
    fact_01.grad_cmp()

    fact_02 = ScatterNonAliasingAddFactory(inputx_shape=(8, 5, 32, 64), updates_shape=(2, 32, 64),
                                           indices=(2, 2),
                                           input_x_dtype=np.float32, updates_dtype=np.float32)
    fact_02.forward_cmp()
    fact_02.grad_cmp()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
With: (inputx_shape=(8,5,32,64,8,2),updates_shape=(5,2), indices= (5,5),input_x_dtype=np.float32,updates_dtype=np.float32)

'''


def test_scatternonaliasingadd_input_5d():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8, 5, 64, 8, 2), updates_shape=(5, 2),
                                        indices=(5, 4),
                                        input_x_dtype=np.float32, updates_dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
With: (inputx_shape=(8,2,3,5,6),updates_shape=(4,), indices= (6,),input_x_dtype=np.float32,updates_dtype=np.float32)

'''


def test_scatternonaliasingadd_input_5d_abnormal():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8, 2, 3, 5, 6), updates_shape=(4,),
                                        indices=(6,),
                                        input_x_dtype=np.float32, updates_dtype=np.float32)
    with pytest.raises(ValueError,
                       match="The 'the dimension of x' should be >= the dimension of indices"):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
With: (inputx_shape=(8,5,32,64,12,8,3),updates_shape=(5,3), indices= (5,6),input_x_dtype=np.float32,updates_dtype=np.float32)
'''


def test_scatternonaliasingadd_input_6d():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8, 5, 32, 12, 8, 3), updates_shape=(5, 3),
                                        indices=(5, 5),
                                        input_x_dtype=np.float32, updates_dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
With: (inputx_shape=(8,5,32,64,12,8,3,2),updates_shape=(5,3,2), indices= (5,6),input_x_dtype=np.float32,updates_dtype=np.float32)
'''


@pytest.mark.parametrize("input_x_dtype", [np.float16, np.float32, np.int32])
def test_scatternonaliasingadd_input_7d(input_x_dtype):
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8, 5, 4, 2, 8, 3, 2), updates_shape=(5, 3, 2),
                                        indices=(5, 5),
                                        input_x_dtype=input_x_dtype, updates_dtype=input_x_dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd   updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:]
ValueError: For 'ScatterNonAliasingAdd', the shape of updates should be [] or updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:]
Check: Invalid Shape
'''


def test_scatternonaliasingadd_exception_indices_1d():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8, 2, 3), indices=(2,), updates_shape=(2, 3),
                                        input_x_dtype=np.float32,
                                        updates_dtype=np.float32)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
ValueError: For 'ScatterNonAliasingAdd', the shape of updates should be [] or updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:]
'''


def test_scatternonaliasingadd_input_exception_update_shape_error():
    fact_01 = ScatterNonAliasingAddFactory(inputx_shape=(8,), indices=(4, 1), updates_shape=(4, 3),
                                           input_x_dtype=np.float32,
                                           updates_dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact_01.forward_mindspore_impl()
    assert "updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:], " \
           "but got x_shape: [8]" in str(err.value)

    fact_02 = ScatterNonAliasingAddFactory(inputx_shape=(8, 1, 2), indices=(2, 1),
                                           updates_shape=(2, 3),
                                           input_x_dtype=np.float32,
                                           updates_dtype=np.float32)
    with pytest.raises(ValueError) as err:
        fact_02.forward_mindspore_impl()
    assert "updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:], " \
           "but got x_shape: [8, 1, 2]" in str(err.value)


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
The `the dimension of x` should be greater or equal to the dimension of indices: 8, but got 5.
'''


def test_scatternonaliasingadd_input_exception_update_shape_error_5d():
    fact_01 = ScatterNonAliasingAddFactory(inputx_shape=(10, 32, 2, 1, 3), indices=(2, 8),
                                           updates_shape=(2, 1),
                                           input_x_dtype=np.float16, updates_dtype=np.float16)
    with pytest.raises(ValueError) as err:
        fact_01.forward_mindspore_impl()
    assert "the dimension of x" in str(err.value)

    fact_02 = ScatterNonAliasingAddFactory(inputx_shape=(10, 32), indices=(2, 8, 5, 6, 7, 1, 2, 5),
                                           updates_shape=(2, 1),
                                           input_x_dtype=np.float16, updates_dtype=np.float16)
    with pytest.raises(ValueError):
        fact_02.forward_mindspore_impl()  #


'''
TEST_SUMMARY:Test operator InplaceAdd,inputx_shape shouble be tensor 
Check:invalid Tensor
'''


@pytest.mark.parametrize("input_x_np", ["1"])
def test_scatternonaliasingadd_input_exception_input_shape_type(input_x_np):
    updates_np = Tensor(np.random.randn(*(4,)).astype(np.float32))
    indices = Tensor(np.random.randint(1, 3, size=(4, 1)).astype(np.int32))

    with pytest.raises(TypeError):
        net = ScatterNonAliasingAdd(input_x_np)


'''
TEST_SUMMARY:Test operator InplaceAdd,inputv_shape shouble be tensor 
'''


@pytest.mark.parametrize("updates_np", ["1", ])
def test_scatternonaliasingadd_input_exception_updates_shape_type(updates_np):
    input_x_np = np.random.randn(*(8,)).astype(np.float32)
    indices = Tensor(np.random.randint(1, 3, size=(4, 1)).astype(np.int32))
    net = ScatterNonAliasingAdd(input_x_np)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(indices, updates_np)


'''
TEST_SUMMARY:Test operator InplaceAdd,inputv_shape shouble be tensor 
'''


@pytest.mark.parametrize("indices", ["1"])
def test_scatternonaliasingadd_input_exception_indices_shape_type(indices):
    input_x_np = np.random.randn(*(8,)).astype(np.float32)
    updates_np = Tensor(np.random.randn(*(4,)).astype(np.float32))
    net = ScatterNonAliasingAdd(input_x_np)
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        out1 = fact(indices, updates_np)


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
TypeError: indices Tensor[Float32].
'''


def test_scatternonaliasingadd_input_dtype_float32_float32():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8,), indices=(4, 1), updates_shape=(4,),
                                        input_x_dtype=np.float32,
                                        updates_dtype=np.float32, indices_type=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
TypeError: 'ScatterNonAliasingAdd' type of `x`  [np.float64, np.int8].
'''


@pytest.mark.parametrize("inputx_dtype", [np.float64, np.int8])
def test_scatternonaliasingadd_input_dtype_float64_int32(inputx_dtype):
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8,), indices=(4, 1), updates_shape=(4,),
                                        input_x_dtype=inputx_dtype,
                                        updates_dtype=inputx_dtype, indices_type=np.int32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator ScatterNonAliasingAdd
TypeError: indices [Float64, np.Int64].
'''


def test_scatternonaliasingadd_input_dtype_float32_float64():
    input_x_dtype = np.float32
    for indices_dtype in [np.float64, np.int64]:
        fact = ScatterNonAliasingAddFactory(inputx_shape=(8,), indices=(4, 1), updates_shape=(4,),
                                            input_x_dtype=input_x_dtype,
                                            updates_dtype=input_x_dtype, indices_type=indices_dtype)
        with pytest.raises(TypeError):
            fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test implicit type
tensorflow不支持隐式转换
'''


def test_scatternonaliasingadd_implicit_type_normal():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8,), indices=(4, 1), updates_shape=(4,),
                                        input_x_dtype=np.float32, updates_dtype=np.float16)
    fact.forward_mindspore_impl()
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY:test implicit type
'''


def test_scatternonaliasingadd_implicit_type_abnormal():
    fact = ScatterNonAliasingAddFactory(inputx_shape=(8,), indices=(4, 1), updates_shape=(4,),
                                        input_x_dtype=np.float16, updates_dtype=np.float32)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()

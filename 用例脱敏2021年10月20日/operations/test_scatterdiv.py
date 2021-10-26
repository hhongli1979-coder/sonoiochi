import numpy as np
from ..share.ops.primitive.scatterdiv_ops import ScatterDivFactory
from ..share.meta import AnyNetFactory
from mindspore.ops import ScatterDiv
from mindspore import Tensor
from mindspore import Parameter
import pytest

'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=1D
'''


def test_scatterdiv_input_2_indice_8_update_8x2():
    fact = ScatterDivFactory(input_shape=(2,), indices_shape=(8,), update_shape=(8,), index_max=1,
                             use_locking=True, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, use_locking=False
'''


def test_scatterdiv_input_3_indice_5x3x8_update_5x3x8():
    fact = ScatterDivFactory(input_shape=(3,), indices_shape=(5, 3, 8), update_shape=(5, 3, 8),
                             index_max=1, use_locking=False, dtype1=np.float16, dtype2=np.int32,
                             dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D
'''


def test_scatterdiv_input_8x5_indice_8x6_update_8x6x5():
    fact = ScatterDivFactory(input_shape=(8, 5), indices_shape=(8, 6), update_shape=(8, 6, 5),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=3D
'''


def test_scatterdiv_input_16x2_indice_8x32x28_update_8x32x28x2():
    fact = ScatterDivFactory(input_shape=(16, 2), indices_shape=(8, 32, 28),
                             update_shape=(8, 32, 28, 2), index_max=5, use_locking=True,
                             dtype1=np.int8, dtype2=np.int32, dtype3=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D
'''


def test_scatterdiv_input_8x12x2_indice_8x32_update_8x32x12x2():
    fact = ScatterDivFactory(input_shape=(8, 12, 2), indices_shape=(8, 32),
                             update_shape=(8, 32, 12, 2), index_max=1, use_locking=True,
                             dtype1=np.int8, dtype2=np.int32, dtype3=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=4D, indices_shape=4D
'''


def test_scatterdiv_input_8x2x12x6_indice_8x32x6x8_update_8x32x6x8x2x12x6():
    fact = ScatterDivFactory(input_shape=(8, 2, 12, 6), indices_shape=(8, 32, 6, 8),
                             update_shape=(8, 32, 6, 8, 2, 12, 6), index_max=1, use_locking=False,
                             dtype1=np.float32, dtype2=np.int32, dtype3=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=5D, indices_shape=3D
'''


def test_scatterdiv_input_8x2x32x6x12_indice_8x32x6x8x2_update_8x32x6x8x2x32x6x12():
    fact = ScatterDivFactory(input_shape=(8, 2, 32, 6, 12), indices_shape=(8, 32, 6),
                             update_shape=(8, 32, 6, 2, 32, 6, 12), index_max=2, use_locking=True,
                             dtype1=np.float16, dtype2=np.int32, dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D, use_locking=True, dtype=uint8
'''


def test_scatterdiv_input_6x8x2_indice_6x8_update_6x8x8x2_dtype1_uint8():
    fact = ScatterDivFactory(input_shape=(6, 8, 2), indices_shape=(6, 8), update_shape=(6, 8, 8, 2),
                             index_max=1, use_locking=True, dtype1=np.uint8, dtype2=np.int32,
                             dtype3=np.uint8)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=6D, indices_shape=2D, use_locking=False, dtype1=int32
'''


# 忽略 Ascend 环境
def test_scatterdiv_input_6x8x2x3x2x3_indice_6x8_update_6x8x8x2x3x2x3_dtype1_int32():
    fact = ScatterDivFactory(input_shape=(6, 8, 2, 3, 2, 3), indices_shape=(6, 8),
                             update_shape=(6, 8, 8, 2, 3, 2, 3), index_max=1, use_locking=False,
                             dtype1=np.int32, dtype2=np.int32, dtype3=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=7D, indices_shape=2D, use_locking=True, dtype1=float16
'''


def test_scatterdiv_input_6x8x2x3x2x3x4_indice_6x6_update_6x6x8x2x3x2x3x4_dtype1_float16():
    fact = ScatterDivFactory(input_shape=(6, 8, 2, 3, 2, 3, 4), indices_shape=(6, 6),
                             update_shape=(6, 6, 8, 2, 3, 2, 3, 4), index_max=1, use_locking=True,
                             dtype1=np.float16, dtype2=np.int32, dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=3D, use_locking=False, dtype1 !=dtype3
'''


def test_scatterdiv_input_5x3_indice_5x8x2_update_5x8x2x3_dtype_convert():
    fact = ScatterDivFactory(input_shape=(5, 3), indices_shape=(5, 8, 2), update_shape=(5, 8, 2, 3),
                             index_max=1, dtype1=np.float16, dtype2=np.int32, dtype3=np.int8)
    fact.forward_mindspore_impl()
    fact = ScatterDivFactory(input_shape=(5, 3), indices_shape=(5, 8, 2), update_shape=(5, 8, 2, 3),
                             index_max=1, dtype1=np.float16, dtype2=np.int32, dtype3=np.int32)
    fact.forward_mindspore_impl()
    fact = ScatterDivFactory(input_shape=(5, 3), indices_shape=(5, 8, 2), update_shape=(5, 8, 2, 3),
                             index_max=1, dtype1=np.float32, dtype2=np.int32, dtype3=np.float16)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=3D, use_locking=False, dtype1 !=dtype3
'''


def test_scatterdiv_input_5x3_indice_5x8x2_update_5x8x2x3_dtype_convert_error():
    fact = ScatterDivFactory(input_shape=(5, 3), indices_shape=(5, 8, 2), update_shape=(5, 8, 2, 3),
                             index_max=1, dtype1=np.int8, dtype2=np.int32, dtype3=np.float16)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()
    fact = ScatterDivFactory(input_shape=(5, 3), indices_shape=(5, 8, 2), update_shape=(5, 8, 2, 3),
                             index_max=1, dtype1=np.int32, dtype2=np.int32, dtype3=np.float16)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()
    fact = ScatterDivFactory(input_shape=(5, 3), indices_shape=(5, 8, 2), update_shape=(5, 8, 2, 3),
                             index_max=1, dtype1=np.int16, dtype2=np.int32, dtype3=np.float32)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D, use_locking=False, dtype1=float64
'''


def test_scatterdiv_input_6x8_indice_6x8_update_6x8x8_dtype1_no_support():
    fact = ScatterDivFactory(input_shape=(6, 8), indices_shape=(6, 8), update_shape=(6, 8, 8),
                             index_max=1, use_locking=False, dtype1=np.float64, dtype2=np.int32,
                             dtype3=np.float64)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D, use_locking=False, dtype2=float32,int64
For 'ScatterSub' type of `indices` should be in [Tensor[Int32]]
'''


def test_scatterdiv_input_6x8x2_indice_6x8_update_6x8x8x2_dtype2_no_support():
    fact = ScatterDivFactory(input_shape=(6, 8, 2), indices_shape=(6, 8), update_shape=(6, 8, 8, 2),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.float32,
                             dtype3=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "For 'ScatterDiv', the type of 'indices' should be Tensor[Int32], " \
           "but got Tensor[Float32]" in str(err.value)

    fact = ScatterDivFactory(input_shape=(6, 8, 2), indices_shape=(6, 8), update_shape=(6, 8, 8, 2),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int64,
                             dtype3=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             update_shape != indices_shape+input_shape[1:]
'''


def test_scatterdiv_update_shape_not_matched():
    fact = ScatterDivFactory(input_shape=(8,), indices_shape=(8, 3, 3), update_shape=(8, 3, 3, 12),
                             index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "For 'ScatterDiv', updates_shape = indices_shape + x_shape[1:]" in str(err.value)

    fact = ScatterDivFactory(input_shape=(8, 2), indices_shape=(8, 3, 3), update_shape=(8, 3, 3),
                             index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             use_locking type != bool
For 'ScatterSub' the type of `use_locking` should be bool
'''


def test_scatterdiv_input_8x6_indice_8x3x3_update_8x3x3x6_locking_type_error():
    fact = ScatterDivFactory(input_shape=(8, 6), indices_shape=(8, 3, 3), update_shape=(8, 3, 3, 6),
                             index_max=1, use_locking="True")
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "For 'ScatterDiv', the type of `use_locking` should be bool, " \
           "but got True with type str." in str(err.value)

    fact = ScatterDivFactory(input_shape=(8, 6), indices_shape=(8, 3, 3), update_shape=(8, 3, 3, 6),
                             index_max=1, use_locking=10)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()
    fact = ScatterDivFactory(input_shape=(8, 6), indices_shape=(8, 3, 3), update_shape=(8, 3, 3, 6),
                             index_max=1, use_locking=Tensor(True))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()
    fact = ScatterDivFactory(input_shape=(8, 6), indices_shape=(8, 3, 3), update_shape=(8, 3, 3, 6),
                             index_max=1, use_locking=None)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_x:tensor,indice:ndarray,update:ndarray
'''


# 忽略 PyNative 模式
def test_scatterdiv_input_tensor_indice_notensor_update_notensor():
    net = ScatterDiv()
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(np.array([[6.0, 6.0, 6.0], [2.0, 2.0, 2.0]]).astype(np.float16)),
             Tensor(np.array([0, 1]).astype(np.int32)),
             Tensor(np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]).astype(np.float16)))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Parameter(Tensor(np.array([[6.0, 6.0, 6.0], [2.0, 2.0, 2.0]]).astype(np.float16)),
                       name='x'), np.array([0, 1]).astype(np.int32),
             Tensor(np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]).astype(np.float16)))
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Parameter(Tensor(np.array([[6.0, 6.0, 6.0], [2.0, 2.0, 2.0]]).astype(np.float16)),
                       name='x'), Tensor(np.array([0, 1]).astype(np.int32)),
             np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]).astype(np.float16))

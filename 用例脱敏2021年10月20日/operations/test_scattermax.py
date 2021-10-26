import numpy as np
from ..share.ops.primitive.scattermax_ops import ScatterMaxFactory
from ..share.utils import allclose_nparray
import pytest

'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D
'''


def test_scattermax_input_2x3x4x5_indice_2x3_update_2x3x3x4():
    fact = ScatterMaxFactory(input_shape=(2, 3, 4), indices_shape=(2, 3), update_shape=(2, 3, 3, 4),
                             index_max=2, use_locking=False, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D
'''


def test_scattermax_input_2x3_indice_2x3_update_2x3x3():
    fact = ScatterMaxFactory(input_shape=(2, 3), indices_shape=(2, 3), update_shape=(2, 3, 3),
                             index_max=2, use_locking=True, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=3D
'''


def test_scattermax_input_2x3_indice_5x3x3_update_5x3x3x3():
    fact = ScatterMaxFactory(input_shape=(2, 3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D
'''


def test_scattermax_input_3_indice_5x3x3_update_5x3x3():
    fact = ScatterMaxFactory(input_shape=(3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=4D, indices_shape=5D
'''


def test_scattermax_input_2x3x4x5_indice_2x3x6x12x2_update_2x3x6x12x2x3x4x5():
    fact = ScatterMaxFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3, 6, 12, 2),
                             update_shape=(2, 3, 6, 12, 2, 3, 4, 5), index_max=2, use_locking=False,
                             dtype1=np.float32, dtype2=np.int32, dtype3=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=5D, indices_shape=4D
'''


def test_scattermax_input_2x3x4x5x12_indice_2x3x6x8_update_2x3x6x8x3x4x5x12():
    fact = ScatterMaxFactory(input_shape=(2, 3, 4, 5, 12), indices_shape=(2, 6, 6, 8),
                             update_shape=(2, 6, 6, 8, 3, 4, 5, 12), index_max=1, use_locking=False,
                             dtype1=np.float32, dtype2=np.int32, dtype3=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=6D, indices_shape=2D
'''


def test_scattermax_input_2x3x4x5x12x12_indice_2x6_update_2x6x3x4x5x12x12():
    fact = ScatterMaxFactory(input_shape=(2, 3, 4, 5, 12, 12), indices_shape=(2, 6),
                             update_shape=(2, 6, 3, 4, 5, 12, 12), index_max=1, use_locking=True,
                             dtype1=np.float32, dtype2=np.int32, dtype3=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=7D, indices_shape=2D
'''


def test_scattermax_input_2x3x4x5x12x12x1_indice_2x6():
    fact = ScatterMaxFactory(input_shape=(2, 3, 4, 5, 12, 12, 1), indices_shape=(2, 6),
                             update_shape=(2, 6, 3, 4, 5, 12, 12, 1), index_max=1, use_locking=True,
                             dtype1=np.float32, dtype2=np.int32, dtype3=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, use_locking=False, dtype=float16
'''


def test_scattermax_input_3_indice_5x3x3_update_5x3x3_float16():
    fact = ScatterMaxFactory(input_shape=(3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, use_locking=False, indices_shape should be Tensor[Int32]
'''


def test_scattermax_indices_exception_dtype():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int64,
                             dtype3=np.float16)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int8,
                             dtype3=np.float16)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int16,
                             dtype3=np.float16)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float32, dtype2=np.int64,
                             dtype3=np.int8)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, int64
'''


def test_scattermax_input_5_indice_5x3x3_update_5x3x3_int64():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.int64, dtype2=np.int32, dtype3=np.int64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, float16
'''


def test_scattermax_input_5_indice_5x3x3_update_5x3x3_float16():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.float16, dtype2=np.int32, dtype3=np.float16)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, int32
'''


def test_scattermax_input_5_indice_5x3x3_update_5x3x3_int32():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.int32, dtype2=np.int32, dtype3=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, float16,int32
'''


def test_scattermax_input_5_indice_5x3x3_update_5x3x3_float16_int32():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.float16, dtype2=np.int32, dtype3=np.int32)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, float32,int32
'''


def test_scattermax_input_5_indice_5x3x3_update_5x3x3_float32_int32():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.float32, dtype2=np.int32, dtype3=np.int32)
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             update_shape != indices_shape+input_shape[1:]
'''


def test_scattermax_input_5_indice_5x3x3_update_5x3x3x4():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 4),
                             index_max=1)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             update_shape != indices_shape+input_shape[1:]
'''


def test_scattermax_input_5_indice_5x3x3_update_5x3x4():
    fact = ScatterMaxFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 4),
                             index_max=1)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             update_shape != indices_shape+input_shape[1:]
'''


def test_scattermax_input_5x2_indice_5x3x3_update_5x3x3():
    fact = ScatterMaxFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             use_locking="12", use_locking=10
'''


def test_scattermax_input_5x2_indice_5x3x3_update_5x3x3x2_locking_string_int():
    fact = ScatterMaxFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, use_locking="12")
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

    fact = ScatterMaxFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, use_locking=10)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             the dtype input != the dtype update
'''


def test_scattermax_input_float32_update_float16():
    fact = ScatterMaxFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, dtype1=np.float32, dtype3=np.float16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             the dtype input not convert the dtype update
'''


def test_scattermax_input_update_exception_dtype():
    fact = ScatterMaxFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, use_locking=False, dtype1=np.float16, dtype2=np.int32,
                             dtype3=np.float32)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()

    fact = ScatterMaxFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, use_locking=False, dtype1=np.int32, dtype2=np.int32,
                             dtype3=np.float16)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()

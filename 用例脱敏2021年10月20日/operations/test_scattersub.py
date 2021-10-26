import numpy as np
from ..share.ops.primitive.scattersub_ops import ScatterSubFactory
from mindspore import Tensor
from ..share.utils import allclose_nparray
import mindspore.ops.operations as op
import pytest

"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=1D
"""


def test_scattersub_input_2_indice_8_update_8x2():
    fact = ScatterSubFactory(
        input_shape=(2,),
        indices_shape=(8,),
        update_shape=(8,),
        index_max=1,
        use_locking=True,
        dtype1=np.float32,
        dtype2=np.int32,
        dtype3=np.float32,
    )
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D
"""


def test_scattersub_input_8x6_indice_8x6_update_8x6x6():
    fact = ScatterSubFactory(
        input_shape=(8, 6),
        indices_shape=(8, 6),
        update_shape=(8, 6, 6),
        index_max=2,
        use_locking=False,
        dtype1=np.float32,
        dtype2=np.int32,
        dtype3=np.float32,
    )
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=3D
Operator[ScatterSub]  input(kNumberTypeInt8,kNumberTypeInt32,kNumberTypeInt8) 
output(kNumberTypeInt8) is not support
"""


def test_scattersub_input_16x32_indice_8x32x28_update_8x32x28x32():
    fact = ScatterSubFactory(
        input_shape=(16, 32),
        indices_shape=(8, 32, 28),
        update_shape=(8, 32, 28, 32),
        index_max=5,
        use_locking=True,
        dtype1=np.int8,
        dtype2=np.int32,
        dtype3=np.int8,
    )
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=3D, use_locking=False
"""


def test_scattersub_input_3_indice_5x3x8_update_5x3x8():
    fact = ScatterSubFactory(
        input_shape=(3,),
        indices_shape=(5, 3, 8),
        update_shape=(5, 3, 8),
        index_max=1,
        use_locking=True,
        dtype1=np.float16,
        dtype2=np.int32,
        dtype3=np.float16,
    )
    fact.loss = 0.05
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D
 Operator[ScatterSub]  input(kNumberTypeInt8,kNumberTypeInt32,kNumberTypeInt8) 
 output(kNumberTypeInt8) is not support.
"""


def test_scattersub_input_8x125x32_indice_8x32_update_8x32x125x32():
    fact = ScatterSubFactory(
        input_shape=(8, 125, 32),
        indices_shape=(8, 32),
        update_shape=(8, 32, 125, 32),
        index_max=2,
        use_locking=True,
        dtype1=np.int8,
        dtype2=np.int32,
        dtype3=np.int8,
    )
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=4D, indices_shape=4D
"""


def test_scattersub_input_8x125x32x6x2_indice_8x32x6x8_update_8x32x6x8x125x32x6():
    fact = ScatterSubFactory(
        input_shape=(8, 125, 32, 6),
        indices_shape=(8, 32, 6, 8),
        update_shape=(8, 32, 6, 8, 125, 32, 6),
        index_max=2,
        use_locking=True,
        dtype1=np.float32,
        dtype2=np.int32,
        dtype3=np.float32,
    )
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=5D-7D, indices_shape=3D
"""


def test_scattersub_input_5d_7d_indice_8x32x6x8x2_update_8x32x6x8x125x32x6x2():
    fact = ScatterSubFactory(
        input_shape=(8, 2, 32, 6, 2),
        indices_shape=(8, 32, 6),
        update_shape=(8, 32, 6, 2, 32, 6, 2),
        index_max=2,
        use_locking=True,
        dtype1=np.int32,
        dtype2=np.int32,
        dtype3=np.int32,
    )
    fact.forward_cmp()
    fact = ScatterSubFactory(
        input_shape=(2, 4, 8, 16, 8, 4),
        indices_shape=(8,),
        update_shape=(8, 4, 8, 16, 8, 4),
        index_max=2,
        use_locking=True,
        dtype1=np.float16,
        dtype2=np.int32,
        dtype3=np.float16,
    )
    fact.forward_cmp()
    fact = ScatterSubFactory(
        input_shape=(2, 4, 8, 16, 8, 4, 2),
        indices_shape=(8,),
        update_shape=(8, 4, 8, 16, 8, 4, 2),
        index_max=2,
        use_locking=True,
        dtype1=np.int32,
        dtype2=np.int32,
        dtype3=np.int32,
    )
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D, use_locking=False, dtype=int64, float32
"""


def test_scattersub_input_6x8x2_indice_6x8_update_6x8x8x2_dtype1_uint8():
    fact = ScatterSubFactory(
        input_shape=(6, 8, 2),
        indices_shape=(6, 5),
        update_shape=(6, 5, 8, 2),
        index_max=1,
        use_locking=True,
        dtype1=np.uint8,
        dtype2=np.int32,
        dtype3=np.uint8,
    )
    fact.forward_cmp()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D, use_locking=False, dtype1 !=dtype3
"""


def test_scattersub_input_6x8_indice_6x8_update_6x8x8_dtype1_dtype3():
    fact = ScatterSubFactory(
        input_shape=(5, 3),
        indices_shape=(5, 8, 2),
        update_shape=(5, 8, 2, 3),
        index_max=1,
        dtype1=np.int8,
        dtype3=np.float16,
    )
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D, use_locking=False,
             dtype1 and dtype3 Implicit Type Conversion , dtype1 > dtype3
"""


def test_scattersub_dtype1_float_dtype3_int():
    fact = ScatterSubFactory(
        input_shape=(5, 3),
        indices_shape=(5, 8, 2),
        update_shape=(5, 8, 2, 3),
        index_max=1,
        dtype1=np.float32,
        dtype3=np.int32,
    )
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D, use_locking=False,
             dtype1 and dtype3 Implicit Type Conversion , dtype1 > dtype3
"""


def test_scattersub_dtype1_float32_dtype3_float16():
    fact = ScatterSubFactory(
        input_shape=(5, 3),
        indices_shape=(5, 8, 2),
        update_shape=(5, 8, 2, 3),
        index_max=1,
        dtype1=np.float32,
        dtype3=np.float16,
    )
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D, use_locking=False,
             dtype1 and dtype3 Implicit Type Conversion , dtype1 > dtype3
"""


def test_scattersub_dtype1_int32_dtype3_uint8():
    fact = ScatterSubFactory(
        input_shape=(5, 3),
        indices_shape=(5, 8, 2),
        update_shape=(5, 8, 2, 3),
        index_max=1,
        dtype1=np.int32,
        dtype3=np.uint8,
    )
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.int32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=2D, indices_shape=2D, use_locking=False, dtype1=float64
"""


def test_scattersub_input_6x8_indice_6x8_update_6x8x8_dtype1_float64():
    fact = ScatterSubFactory(
        input_shape=(6, 8),
        indices_shape=(6, 8),
        update_shape=(6, 8, 8),
        index_max=1,
        use_locking=False,
        dtype1=np.float64,
        dtype2=np.int32,
        dtype3=np.float64,
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D, use_locking=False, dtype2 error
For 'ScatterSub' type of `indices` should be in [Tensor[Int32]]
"""


def test_scattersub_input_6x8x2_indice_6x8_update_6x8x8x2_dtype2_error():
    fact = ScatterSubFactory(
        input_shape=(6, 8, 2),
        indices_shape=(6, 8),
        update_shape=(6, 8, 8, 2),
        index_max=1,
        use_locking=False,
        dtype1=np.float32,
        dtype2=np.float32,
        dtype3=np.float32,
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert (
            "For 'ScatterSub', the type of 'indices' should be Tensor[Int32], "
            "but got Tensor[Float32]" in str(err.value)
    )

    fact = ScatterSubFactory(
        input_shape=(6, 8, 2),
        indices_shape=(6, 8),
        update_shape=(6, 8, 8, 2),
        index_max=1,
        use_locking=False,
        dtype1=np.float32,
        dtype2=np.int64,
        dtype3=np.float32,
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = ScatterSubFactory(
        input_shape=(6, 8, 2),
        indices_shape=(6, 8),
        update_shape=(6, 8, 8, 2),
        index_max=1,
        use_locking=False,
        dtype1=np.float32,
        dtype2=np.int8,
        dtype3=np.float32,
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             update_shape != indices_shape+input_shape[1:]
"""


def test_scattersub_input_8_update_8x3x3x12():
    fact = ScatterSubFactory(
        input_shape=(8,),
        indices_shape=(8, 3, 3),
        update_shape=(8, 3, 3, 12),
        index_max=1,
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "For 'ScatterSub', updates_shape = indices_shape + x_shape[1:]" in str(
        err.value
    )


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             update_shape != indices_shape+input_shape[1:]
"""


def test_scattersub_input_8x2_update_8x3x3():
    fact = ScatterSubFactory(
        input_shape=(8, 2), indices_shape=(8, 3, 3), update_shape=(8, 3, 3), index_max=1
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             use_locking="True"
For 'ScatterSub' the type of `use_locking` should be bool
"""


def test_scattersub_input_8x6_indice_8x3x3_update_8x3x3x6_locking_str():
    fact = ScatterSubFactory(
        input_shape=(8, 6),
        indices_shape=(8, 3, 3),
        update_shape=(8, 3, 3, 6),
        index_max=1,
        use_locking="True",
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert (
            "For 'ScatterSub', the type of `use_locking` should be bool, but got True with type str."
            in str(err.value)
    )


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             use_locking=10
"""


def test_scattersub_input_8x6_indice_8x3x3_update_8x3x3x6_locking_int():
    fact = ScatterSubFactory(
        input_shape=(8, 6),
        indices_shape=(8, 3, 3),
        update_shape=(8, 3, 3, 6),
        index_max=1,
        use_locking=10,
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             use_locking=Tensor(True)
"""


def test_scattersub_input_8x6_indice_8x3x3_update_8x3x3x6_locking_tensor():
    fact = ScatterSubFactory(
        input_shape=(8, 6),
        indices_shape=(8, 3, 3),
        update_shape=(8, 3, 3, 6),
        index_max=1,
        use_locking=Tensor(True),
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             use_locking=None
"""


def test_scattersub_input_8x6_indice_8x3x3_update_8x3x3x6_locking_none():
    fact = ScatterSubFactory(
        input_shape=(8, 6),
        indices_shape=(8, 3, 3),
        update_shape=(8, 3, 3, 6),
        index_max=1,
        use_locking=None,
    )
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:], input not parameter
"""


def test_scattersub_input_8x6_indice_8x3x3_update_8x3x3x6_not_parameter():
    inputa = np.random.randn(2, 3).astype(np.float32)
    indices = Tensor(np.array([[0, 1]]).astype(np.int32))
    updates = Tensor(np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]).astype(np.float32))
    net = op.ScatterSub()
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(inputa, indices, updates)

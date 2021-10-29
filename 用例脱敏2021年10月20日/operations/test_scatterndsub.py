from ..share.ops.primitive.scatterndsub_ops import ScatterNdSubFactory
from ..share.ops.primitive.scatterndsub_ops import ScatterNdSub
import pytest
import numpy as np
from mindspore import Parameter
from mindspore import Tensor
from ..share.utils import allclose_nparray

'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=3D, indices_shape=2D
'''


def test_scatterndsub_input_2x3x4_indice_2x3_update_2():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4),
                               indices_shape=(2, 3), update_shape=(2,), index_max=2)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=7D, indices_shape=4D
'''


def test_scatterndsub_input_2x3x4x5x6x7x8_indice_6x8x3x4_update_6x8x3x6x7x8():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5, 6, 7, 8),
                               indices_shape=(6, 8, 3, 4), update_shape=(6, 8, 3, 6, 7, 8),
                               index_max=2)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=5D, indices_shape=3D
'''


def test_scatterndsub_input_2x3x5x6x7_indice_5x3x3_update_5x3x6x7():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 5, 6, 7),
                               indices_shape=(5, 3, 3), update_shape=(5, 3, 6, 7), index_max=1)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=1D, indices_shape=5D
'''


def test_scatterndsub_input_3_indice_4x2x5x1_update_4x2x5():
    fact = ScatterNdSubFactory(input_shape=(3), indices_shape=(4, 2, 5, 1),
                               update_shape=(4, 2, 5,), index_max=1)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=2D, indices_shape=6D, use_locking=False
'''


def test_scatterndsub_input_2x3_indice_4x2x5x3x3x1_update_4x2x5x3x3x3():
    fact = ScatterNdSubFactory(input_shape=(2, 3), indices_shape=(4, 2, 5, 3, 3, 1),
                               update_shape=(4, 2, 5, 3, 3, 3), index_max=1, use_locking=False)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=4D, indices_shape=7D, use_locking=False
'''


def test_scatterndsub_input_2x3x4x5_indice_4x5x6x7x2x3x2_update_4x5x6x7x2x3x2():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5),
                               indices_shape=(4, 5, 6, 7, 2, 3, 2),
                               update_shape=(4, 5, 6, 7, 2, 3, 4, 5),
                               index_max=1, use_locking=False)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试，input_shape=6D, indices_shape=1D
'''


def test_scatterndsub_input_2x3x4x5x6x7_indice_2_update_4x5x6x7():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5, 6, 7),
                               indices_shape=(2,), update_shape=(4, 5, 6, 7), index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试，update_shape != indices_shape[:-1]+input
shape[indices_shape[-1]:]
'''


def test_scatterndsub_input_2x3x4x5_indice_3x4x5_update_5x3x3x4():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(3, 4, 5),
                               update_shape=(5, 3, 3, 4), index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试，use_locking="true"
'''


def test_scatterndsub_locking_string():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5),
                               indices_shape=(5, 3, 3), update_shape=(5, 3, 5),
                               index_max=1, use_locking="true")
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试，use_locking=10
'''


def test_scatterndsub_locking_int():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, use_locking=10)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，dtype1 = dtype3 = float32
'''


def test_scatterndsub_dtype13_float32():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3),
                               update_shape=(2, 5), index_max=1, dtype1=np.float32,
                               dtype3=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，dtype1 = dtype3 = int32
'''


def test_scatterndsub_dtype13_int32():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3),
                               update_shape=(2, 5), index_max=1, dtype1=np.int32, dtype3=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，dtype1 = dtype3 = float16
'''


def test_scatterndsub_dtype13_float16():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3),
                               update_shape=(2, 5), index_max=1, dtype1=np.float16,
                               dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，dtype1 = dtype3 = int8
'''


def test_scatterndsub_dtype13_int8():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3),
                               update_shape=(2, 5), input_low=-63, input_high=63,
                               update_low=-3, update_high=3,
                               index_max=1, dtype1=np.int8, dtype3=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，dtype1 = dtype3 = uint8
'''


def test_scatterndsub_dtype13_uint8():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3),
                               update_shape=(2, 5), input_low=128, input_high=255, update_low=0,
                               update_high=7, index_max=1, dtype1=np.uint8, dtype3=np.uint8)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子异常正向测试，dtype1 = dtype3 = uint32
'''


def test_scatterndsub_dtype13_uint32():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3), update_shape=(2, 5),
                               index_max=1, dtype1=np.uint32, dtype3=np.uint32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，dtype input != dtype update, (dtype1!=dtype3)
'''


def test_scatterndsub_input_float32_update_float16():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype1=np.float32,
                               dtype3=np.float16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，update: dtype3 =int16 != float32 = dtype1
'''


def test_scatterndsub_input_float32_update_int16():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype3=np.int16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，update: dtype3 =int8 != float32
'''


def test_scatterndsub_input_update_int8():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype3=np.int8)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，update: dtype3 =int64 != float32
'''


def test_scatterndsub_input_update_int64():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype3=np.int64)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试，dtype 1 !=float32
'''


def test_scatterndsub_input_dtype_float16():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype1=np.float16)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试， dtype2 !=int32
'''


def test_scatterndsub_indice_dtype_int64():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, use_locking=False,
                               dtype1=np.float32, dtype2=np.int64, dtype3=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试, input_data is not a parameter
'''


def test_scatterndsub_input_tuple():
    input_data = (2, 3, 4, 5)
    indices_np = np.random.randint(1, size=(5, 3, 3)).astype(np.int32)
    update_np = np.random.randn(*(5, 3, 5)).astype(np.float32)
    net = ScatterNdSub(input_data, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(Tensor(indices_np), Tensor(update_np))


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=6D, indices_shape=4D, use_locking=False,
dtyp1=float32, dtype3=float16
'''


def test_scatterndsub_input_2x3x4x5x2x3_indice_2x2x3x3_update_2x2x3x5x2x3():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5, 2, 3), indices_shape=(2, 2, 3, 3),
                               update_shape=(2, 2, 3, 5, 2, 3),
                               index_max=1, dtype1=np.float32, dtype3=np.float16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdSub算子正向测试，input_shape=7D, indices_shape=6D, use_locking=False,
dtyp1=float32, dtype3=int32
'''


def test_scatterndsub_input_2x3x4x5x2x3x2_indice_4x2x3x3x4x4_update_4x2x3x3x4x2x3x2():
    fact = ScatterNdSubFactory(input_shape=(2, 3, 4, 5, 2, 3, 2),
                               indices_shape=(4, 2, 3, 3, 4, 4),
                               update_shape=(4, 2, 3, 3, 4, 2, 3, 2),
                               index_max=1, dtype1=np.float32, dtype3=np.int32)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试, indices should be int32, but got float32
'''


def test_scatterndsub_indices_float32():
    input_data = Parameter(Tensor(np.array([1, 2, 3, 4]).astype(np.float32)), name="x")
    indices_np = np.random.randint(1, size=(5, 3, 3)).astype(np.float32)
    update_np = np.random.randn(*(5, 3, 5)).astype(np.float32)
    net = ScatterNdSub(input_data, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(Tensor(indices_np), Tensor(update_np))


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试, updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:]
             updates_shape = (5, 3, 4), but got (5, 3, 5)

'''


def test_scatterndsub_udpates_5x3x5():
    input_data = Parameter(Tensor(np.random.randint(1, 3,
                                                    size=(2, 2, 4, 4)).astype(np.float32)),
                           name="x")
    indices_np = np.random.randint(1, size=(5, 3, 3)).astype(np.int32)
    update_np = np.random.randn(*(5, 3, 5)).astype(np.float32)
    net = ScatterNdSub(input_data, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(Tensor(indices_np), Tensor(update_np))

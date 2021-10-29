from ..share.ops.primitive.scatterndadd_ops import ScatterNdAdd
from ..share.ops.primitive.scatterndadd_ops import ScatterNdAddFactory
import numpy as np
from mindspore import Tensor
from mindspore import Parameter
from ..share.utils import allclose_nparray
import pytest

'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，input_shape=3D, indices_shape=2D
'''


def test_scatterndadd_input_2x3x4_indice_2x3_update_2():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4), indices_shape=(2, 3), update_shape=(2,),
                               index_max=2)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，input_shape=7D, indices_shape=4D
'''


def test_scatterndadd_input_2x3x4x5x6x7x8_indice_6x8x3x4_update_6x8x3x6x7x8():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5, 6, 7, 8), indices_shape=(6, 8, 3, 4),
                               update_shape=(6, 8, 3, 6, 7, 8), index_max=2)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，input_shape=5D, indices_shape=3D
'''


def test_scatterndadd_input_2x3x5x6x7_indice_5x3x3_update_5x3x6x7():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 5, 6, 7), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 6, 7), index_max=1)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，input_shape=1D, indices_shape=5D
'''


def test_scatterndadd_input_3_indice_4x2x5x1_update_4x2x5():
    fact = ScatterNdAddFactory(input_shape=(3), indices_shape=(4, 2, 5, 1),
                               update_shape=(4, 2, 5,), index_max=1)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，input_shape=2D, indices_shape=6D, use_locking=False
'''


def test_scatterndadd_input_2x3_indice_4x2x5x3x3x1_update_4x2x5x3x3x3():
    fact = ScatterNdAddFactory(input_shape=(2, 3), indices_shape=(4, 2, 5, 3, 3, 1),
                               update_shape=(4, 2, 5, 3, 3, 3), index_max=1, use_locking=False)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，input_shape=4D, indices_shape=7D, use_locking=False
'''


def test_scatterndadd_input_2x3x4x5_indice_4x5x6x7x2x3x2_update_4x5x6x7x2x3x2():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(4, 5, 6, 7, 2, 3, 2),
                               update_shape=(4, 5, 6, 7, 2, 3, 4, 5), index_max=1,
                               use_locking=False)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向异常测试，input_shape=6D, indices_shape=1D
indices_shape>1D
'''


def test_scatterndadd_input_2x3x4x5x6x7_indice_2_update_4x5x6x7():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5, 6, 7), indices_shape=(2,),
                               update_shape=(4, 5, 6, 7), index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向异常测试，update_shape != indices_shape[:-1]+input
shape[indices_shape[-1]:]
'''


def test_scatterndadd_input_2x3x4x5_indice_3x4x5_update_5x3x3x4():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(3, 4, 5),
                               update_shape=(5, 3, 3, 4), index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


# 以下2例  测试use_locking 的数据类型异常的情况
# 包含string, int

'''
TEST_SUMMARY:ScatterNdAdd算子正向异常测试，use_locking="true"
'''


def test_scatterndadd_locking_string():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, use_locking="true")
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向异常测试，use_locking=10
'''


def test_scatterndadd_locking_int():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, use_locking=10)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


# 以下6例，测试满足dtype1 = dtype3时，使用不同数据类型的情况
# 覆盖数据类型有 float32, int32, float16, int8, uint8
# 以及一个异常测试用例 uint32

'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，dtype1 = dtype3 = float32
'''


def test_scatterndadd_dtype13_float32():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3), update_shape=(2, 5),
                               index_max=1, dtype1=np.float32, dtype3=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，dtype1 = dtype3 = int32
'''


def test_scatterndadd_dtype13_int32():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3), update_shape=(2, 5),
                               index_max=1, dtype1=np.int32, dtype3=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，dtype1 = dtype3 = float16
'''


def test_scatterndadd_dtype13_float16():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3), update_shape=(2, 5),
                               index_max=1, dtype1=np.float16, dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，dtype1 = dtype3 = int8
'''


def test_scatterndadd_dtype13_int8():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3), update_shape=(2, 5),
                               index_max=1, dtype1=np.int8, dtype3=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，dtype1 = dtype3 = uint8
'''


def test_scatterndadd_dtype13_uint8():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3), update_shape=(2, 5),
                               index_max=1, dtype1=np.uint8, dtype3=np.uint8)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子异常正向测试，dtype1 = dtype3 = uint32
'''


def test_scatterndadd_dtype13_uint32():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(2, 3), update_shape=(2, 5),
                               index_max=1, dtype1=np.uint32, dtype3=np.uint32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
以下测试 dtype1 != dtype3 的情况
dtype1 = float32 , dtype3可以隐式类型转换成float32,从而转化为dtype1 = dtype3
dtype3 = float32 , dtype1不能转换
'''

'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，dtype input != dtype update, (dtype1!=dtype3)
'''


def test_scatterndadd_input_float32_update_float16():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype1=np.float32,
                               dtype3=np.float16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，update: dtype3 =int16 != float32 = dtype1
'''


def test_scatterndadd_input_float32_update_int16():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype3=np.int16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，update: dtype3 =int8 != float32
'''


def test_scatterndadd_input_update_int8():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype3=np.int8)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，update: dtype3 =int64 != float32
'''


def test_scatterndadd_input_update_int64():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype3=np.int64)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，update: dtype3 =float16 != float32, input_shape 6D
'''


def test_scatterndadd_input_6d_update_float16():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5, 4, 6), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5, 4, 6), index_max=1, dtype3=np.float16)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdAdd算子正向测试，update: dtype3 =int32 != float32, input_shape 7D
'''


def test_scatterndadd_input_7d_update_int32():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5, 4, 6, 4), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5, 4, 6, 4), index_max=1, dtype3=np.int32)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterNdAdd算子正向异常测试，dtype 1 !=float32
'''


def test_scatterndadd_input_dtype_float16():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, dtype1=np.float16)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


# 以下1例，测试 dtype2 != int32

'''
TEST_SUMMARY:ScatterNdAdd算子正向异常测试， dtype2 !=int32
'''


def test_scatterndadd_indice_dtype_int64():
    fact = ScatterNdAddFactory(input_shape=(2, 3, 4, 5), indices_shape=(5, 3, 3),
                               update_shape=(5, 3, 5), index_max=1, use_locking=False,
                               dtype1=np.float32, dtype2=np.int64, dtype3=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_cmp()


'''
TEST_SUMMARY:ScatterNdAdd算子正向异常测试, input_data is not a parameter
'''


def test_scatterndadd_input_tuple():
    input_data = (2, 3, 4, 5)
    indices_np = np.random.randint(1, size=(5, 3, 3)).astype(np.int32)
    update_np = np.random.randn(*(5, 3, 5)).astype(np.float32)
    net = ScatterNdAdd(input_data, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(Tensor(indices_np), Tensor(update_np))


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试, indices should be int32, but got float32
'''


def test_scatterndadd_indices_float32():
    input_data = Parameter(Tensor(np.array([1, 2, 3, 4]).astype(np.float32)), name="x")
    indices_np = np.random.randint(1, size=(5, 3, 3)).astype(np.float32)
    update_np = np.random.randn(*(5, 3, 5)).astype(np.float32)
    net = ScatterNdAdd(input_data, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(Tensor(indices_np), Tensor(update_np))


'''
TEST_SUMMARY:ScatterNdSub算子正向异常测试, updates_shape = indices_shape[:-1] + x
shape[indices_shape[-1]:] updates_shape = (5, 3, 4), but got (5, 3, 5)
'''


def test_scatterndadd_udpates_5x3x5():
    input_data = Parameter(Tensor(np.random.randint(1, 3, size=(2, 2, 4, 4)).astype(np.float32)),
                           name="x")
    indices_np = np.random.randint(1, size=(5, 3, 3)).astype(np.int32)
    update_np = np.random.randn(*(5, 3, 5)).astype(np.float32)
    net = ScatterNdAdd(input_data, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(Tensor(indices_np), Tensor(update_np))

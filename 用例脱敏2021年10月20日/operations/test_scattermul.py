from ..share.ops.primitive.scattermul_ops import ScatterMulFactory
import numpy as np
from mindspore import Tensor
from ..share.utils import allclose_nparray
import mindspore.ops.operations as op
import pytest

'''
TEST_SUMMARY:ScatterMul算子正向测试，input_2x3x4_indice_2x3_update_2x3x3x4
'''


def test_scattermul_input_2x3x4_indice_2x3_update_2x3x3x4():
    fact = ScatterMulFactory(input_shape=(2, 3, 4), indices_shape=(2, 3), update_shape=(2, 3, 3, 4),
                             index_max=2)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_2x3x4_indice_2x3_update_2x3x3x4x2
input_shape=4D-7D
'''


def test_scattermul_input_2x3x4_indice_2x3_update_2x3x3x4x2():
    fact = ScatterMulFactory(input_shape=(2, 3, 4, 2), indices_shape=(2, 3),
                             update_shape=(2, 3, 3, 4, 2), index_max=2)
    fact.forward_cmp()

    fact = ScatterMulFactory(input_shape=(2, 3, 4, 2, 3), indices_shape=(2, 3),
                             update_shape=(2, 3, 3, 4, 2, 3), index_max=2)
    fact.forward_cmp()

    fact = ScatterMulFactory(input_shape=(2, 3, 4, 2, 3, 4), indices_shape=(2, 3),
                             update_shape=(2, 3, 3, 4, 2, 3, 4), index_max=2)
    fact.forward_cmp()

    fact = ScatterMulFactory(input_shape=(2, 3, 4, 2, 3, 4, 2), indices_shape=(2, 3),
                             update_shape=(2, 3, 3, 4, 2, 3, 4, 2), index_max=2)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_2x3_indice_2x3_update_2x3x3
'''


def test_scattermul_input_2x3_indice_2x3_update_2x3x3():
    fact = ScatterMulFactory(input_shape=(2, 3), indices_shape=(2, 3), update_shape=(2, 3, 3),
                             index_max=2)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_2x3_indice_5x3x3_update_5x3x3x3
'''


def test_scattermul_input_2x3_indice_5x3x3_update_5x3x3x3():
    fact = ScatterMulFactory(input_shape=(2, 3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 3),
                             index_max=1)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_3_indice_5x3x3_update_5x3x3
'''


def test_scattermul_input_3_indice_5x3x3_update_5x3x3():
    fact = ScatterMulFactory(input_shape=(3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_3_indice_5x3x3_update_5x3x3
'''


def test_scattermul_input_3_indice_5x3x3_update_5x3x3_uselocking_false():
    fact = ScatterMulFactory(input_shape=(3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_shape=1D, indices_shape3D, use_locking=False, dtype=float16
'''


def test_scattermul_input_3_indice_5x3x3_update_5x3x3_float16():
    fact = ScatterMulFactory(input_shape=(3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float16, dtype2=np.int32,
                             dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_shape=1D, indices_shape=3D, int32
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_int32():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.int32, dtype2=np.int32, dtype3=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_shape=1D, indices_shape=3D, int8
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_int8():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.int8, dtype2=np.int32, dtype3=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input_shape=1D, indices_shape=3D, uint8
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_uint8():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.uint8, dtype2=np.int32, dtype3=np.uint8)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向测试，the dtype input != the dtype update，dtype1=dtype3,.
'''


def test_scattermul_input_indice_float32_update_int32():
    fact = ScatterMulFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, dtype1=np.float32, dtype2=np.int32, dtype3=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，update_shape != indices_shape+input_shape[1:]
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3x4():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 4),
                             index_max=1)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，update_shape != indices_shape+input_shape[1:]
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x4():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 4),
                             index_max=1)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，update_shape != indices_shape+input_shape[1:]
'''


def test_scattermul_input_5x2_indice_5x3x3_update_5x3x3():
    fact = ScatterMulFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，use_locking="12"
'''


def test_scattermul_input_5x2_indice_5x3x3_update_5x3x3x2_locking_string():
    fact = ScatterMulFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, use_locking="12")
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，dtype indices !=int
'''


def test_scattermul_indices_float32():
    fact = ScatterMulFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, dtype2=np.float32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，indices dtype2 = int16 !=int32
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_int16_int32():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.int16, dtype2=np.int16,
                             dtype3=np.int16)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，indices dtype2 = int8 !=uint8
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_int8_uint8():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.int8, dtype2=np.int32,
                             dtype3=np.uint8)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，indices dtype2 = int8 !=uint8
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_float64_float64():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float64, dtype2=np.int32,
                             dtype3=np.float64)
    with pytest.raises(Exception):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向异常测试，dtype13=np.int8,indices dtype2 = int64 !=int32
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_int64():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.int8, dtype2=np.int64, dtype3=np.int8)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向测试，隐式转换类型验证正常用例
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_f32_dtype3_int32():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.float32, dtype3=np.int32)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.float32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterMul算子正向测试，隐式转换类型验证正常用例
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_int64_dtype3_int8():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.int32, dtype3=np.int8)
    out_me = fact.forward_mindspore_impl()
    fact.update_np = fact.update_np.astype(np.int32)
    out_tf = fact.forward_tensorflow_impl()
    allclose_nparray(out_tf, out_me, 0.001, 0.001)


'''
TEST_SUMMARY:ScatterMul算子正向测试，隐式转换类型验证异常用例
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_int64_dtype3_int32():
    fact = ScatterMulFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, dtype1=np.int8, dtype3=np.float32)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:ScatterMul算子正向测试，input not parameter
'''


def test_scattermul_input_5_indice_5x3x3_update_5x3x3_not_parameter():
    input_np = np.random.randn(2, 3).astype(np.float32)
    indices = Tensor(np.array([0, 1]).astype(np.int32))
    updates = Tensor(np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]).astype(np.float32))
    net = op.ScatterMul()
    with pytest.raises(TypeError):
        net(input_np, indices, updates)

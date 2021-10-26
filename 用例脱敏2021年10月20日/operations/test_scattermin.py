import numpy as np
from ..share.ops.primitive.scattermin_ops import ScatterMinFactory
from ..share.ops.primitive.scattermin_ops import ScatterMin
from mindspore.common.parameter import Parameter
from mindspore import Tensor
import mindspore
import pytest

'''
TEST_SUMMARY:scattermin算子正向用例：input_x=3d,indices=5d
'''


def test_scattermin_input_3d_indice_5d():
    fact = ScatterMinFactory(input_shape=(4, 3, 4), indices_shape=(6, 5, 3, 4, 8),
                             update_shape=(6, 5, 3, 4, 8, 3, 4), index_max=4)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子正向用例：input_x=2d,indices=7d
'''


def test_scattermin_input_2d_indice_7d():
    fact = ScatterMinFactory(input_shape=(2, 3), indices_shape=(2, 3, 4, 8, 1, 3, 2),
                             update_shape=(2, 3, 4, 8, 1, 3, 2, 3), index_max=2, use_locking=True,
                             dtype3=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子正向用例：input_x=1d,indices=6d
'''


def test_scattermin_input_1d_indice_6d():
    fact = ScatterMinFactory(input_shape=(128,), indices_shape=(32, 2, 4, 6, 11, 2),
                             update_shape=(32, 2, 4, 6, 11, 2), index_max=128, dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子正向用例：input_x=1d,indices=3d
'''


def test_scattermin_input_1d_indice_3d():
    fact = ScatterMinFactory(input_shape=(3), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=3, use_locking=True, dtype1=np.float16, dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子正向用例：input_x=4d,indices=4d
'''


def test_scattermin_input_4d_indice_4d():
    fact = ScatterMinFactory(input_shape=(3, 6, 8, 5), indices_shape=(5, 3, 3, 2),
                             update_shape=(5, 3, 3, 2, 6, 8, 5), index_max=3, dtype1=np.int32,
                             dtype3=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子正向用例：input_x=5d,indices=2d
'''


def test_scattermin_input_5d_indice_2d():
    fact = ScatterMinFactory(input_shape=(4, 4, 8, 2, 9), indices_shape=(5, 3),
                             update_shape=(5, 3, 4, 8, 2, 9), index_max=4, use_locking=True,
                             dtype1=np.float16, dtype3=np.int32)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子正向用例：input_x=6d,indices=2d
'''


def test_scattermin_input_6d_indice_2d():
    fact = ScatterMinFactory(input_shape=(8, 2, 8, 16, 4, 32), indices_shape=(8, 3),
                             update_shape=(8, 3, 2, 8, 16, 4, 32), index_max=8, use_locking=True,
                             dtype1=np.int32, dtype3=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子正向用例：input_x=7d,indices=1d
'''


def test_scattermin_input_7d_indice_1d():
    fact = ScatterMinFactory(input_shape=(3, 6, 8, 3, 1, 32, 4), indices_shape=(10),
                             update_shape=(10, 6, 8, 3, 1, 32, 4), index_max=3, use_locking=False,
                             dtype1=np.float16, dtype3=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:scattermin算子异常用例：indices数据类型为int8
'''


def test_scattermin_input_5_indice_5x3x3_update_5x3x3_float16_int8():
    fact = ScatterMinFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.float16, dtype2=np.int8,
                             dtype3=np.float16)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:scattermin算子异常用例：input_x数据类型为int8
'''


def test_scattermin_input_5_indice_5x3x3_update_5x3x3_int8_int64():
    fact = ScatterMinFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1, use_locking=False, dtype1=np.int8, dtype2=np.int32,
                             dtype3=np.int8)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:scattermin异常用例：隐式类型转换失败
'''


def test_scattermin_input_broadcast_error():
    fact = ScatterMinFactory(input_shape=(3, 6), indices_shape=(10), update_shape=(10, 6),
                             index_max=3, use_locking=False, dtype1=np.float16, dtype3=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:scattermin异常用例：input_x为Tensor
'''


# 忽略 PyNative 模式
def test_scattermin_input_tensor():
    input_x = Tensor(np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]), mindspore.float32)
    indices = Tensor(np.array([[0, 0], [1, 1]]), mindspore.int32)
    update = Tensor(np.ones([2, 2, 3]), mindspore.float32)
    fact = ScatterMin(input_x, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(indices, update)


'''
TEST_SUMMARY:scattermin异常用例：indices为list
'''


def test_scattermin_indices_list():
    input_x = Parameter(Tensor(np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]), mindspore.float32),
                        name="input_x")
    indices = list(np.array([[0, 0], [1, 1]]).astype(np.int32))
    update = Tensor(np.ones([2, 2, 3]), mindspore.float32)
    fact = ScatterMin(input_x, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(indices, update)


'''
TEST_SUMMARY:scattermin异常用例：update为元组
'''


def test_scattermin_update_tuple():
    input_x = Parameter(Tensor(np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]), mindspore.float32),
                        name="input_x")
    indices = Tensor(np.array([[0, 0], [1, 1]]), mindspore.int32)
    update = tuple(np.ones([2, 2, 3]).astype(np.float32))
    fact = ScatterMin(input_x, False)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(indices, update)


'''
TEST_SUMMARY:scattermin异常用例：update_shape！=indices_shape+input_shape(1:)
'''


def test_scattermin_input_5_indice_5x3x3_update_5x3x3x4():
    fact = ScatterMinFactory(input_shape=(5), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 5),
                             index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:scattermin异常用例：update_shape！=indices_shape+input_shape(1:)
'''


def test_scattermin_input_5x2_indice_5x3x3_update_5x3x3():
    fact = ScatterMinFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3),
                             index_max=1)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:scattermin异常用例：use_locking=int
'''


def test_scattermin_input_5x2_indice_5x3x3_update_5x3x3x2_locking_string():
    fact = ScatterMinFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, use_locking=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:scattermin异常用例:indices dtype = float32
'''


def test_scattermin_indices_float32():
    fact = ScatterMinFactory(input_shape=(5, 2), indices_shape=(5, 3, 3), update_shape=(5, 3, 3, 2),
                             index_max=1, dtype2=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

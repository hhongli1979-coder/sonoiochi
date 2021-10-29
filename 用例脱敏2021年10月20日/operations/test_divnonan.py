import numpy as np
from ..share.ops.primitive.divnonan_ops import DivNoNanFactory
import pytest
import mindspore.ops as ops
import mindspore
from mindspore import Tensor
from ..share.utils import allclose_nparray

'''
TEST_SUMMARY:divnonan算子测试，input (240, ), (240, )
'''


def test_divnonan_input_1d():
    fact = DivNoNanFactory((240,), (240,), dtypex=np.float32, dtypey=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input (1024, 128), (1024, 1)
'''


def test_divnonan_input_2d():
    fact = DivNoNanFactory((1024, 128), (1024, 1), dtypex=np.float16, dtypey=np.float16)
    fact.forward_cmp()
    input_grad_tf_a, input_grad_tf_b = fact.grad_tensorflow_impl()
    input_grad_mindspore_a, input_grad_mindspore_b = fact.grad_mindspore_impl()
    allclose_nparray(input_grad_tf_a, input_grad_mindspore_a, 0.01, 0.01)
    allclose_nparray(input_grad_tf_b, input_grad_mindspore_b, 0.003, 0.003)


'''
TEST_SUMMARY:divnonan算子测试，input (32, 8, 8), (32, 8, 8)
'''


def test_divnonan_input_3d():
    fact = DivNoNanFactory((32, 8, 8), (32, 8, 8), dtypex=np.int32, dtypey=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input (32, 8, 8), (32, 8, 8)
'''


def test_divnonan_input_3d_int64():
    fact = DivNoNanFactory((32, 8, 8), (32, 8, 8), dtypex=np.int64, dtypey=np.int64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input (8,1,4,6), (8,1,4,6)
divnonan算子反向会用到P.Neg算子，Neg算子不支持int8,uint8,divnonan算子反向也不支持int8,uint8
'''


def test_divnonan_input_4d_int8():
    fact = DivNoNanFactory((8, 1, 4, 6), (8, 1, 4, 6), dtypex=np.int8, dtypey=np.int8)
    fact.forward_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input (8,16,4,8), (4,8)
'''


def test_divnonan_input_4d():
    fact = DivNoNanFactory((8, 16, 4, 8), (4, 8), dtypex=np.float16, dtypey=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input (12,11,8,16,10), (12,11,8,1,1)
divnonan算子反向会用到P.Neg算子，Neg算子不支持int8,uint8,divnonan算子反向也不支持int8,uint8
'''


def test_divnonan_input_5d_uint8():
    fact = DivNoNanFactory((12, 11, 8, 16, 10), (12, 11, 8, 1, 1), dtypex=np.uint8, dtypey=np.uint8)
    fact.forward_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input (12,11,8,16,10), (1,1,8,1,1)
'''


def test_divnonan_input_5d():
    fact = DivNoNanFactory((12, 11, 8, 16, 10), (1, 1, 8, 1, 1), dtypex=np.float32, dtypey=np.uint8)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input (16,8,4,32,5,11), (32,5,11)
'''


def test_divnonan_input_6d():
    fact = DivNoNanFactory((16, 8, 4, 32, 5, 11), (32, 5, 11), dtypex=np.float32, dtypey=np.float16)
    fact.forward_cmp()
    input_grad_tf_a, input_grad_tf_b = fact.grad_tensorflow_impl()
    input_grad_mindspore_a, input_grad_mindspore_b = fact.grad_mindspore_impl()
    allclose_nparray(input_grad_tf_a, input_grad_mindspore_a, 0.01, 0.01)
    allclose_nparray(input_grad_tf_b, input_grad_mindspore_b, 0.003, 0.003)


'''
TEST_SUMMARY:divnonan算子测试，input (128,2,4,1,11,5,4), (128,2,4,1,11,5,4)
'''


def test_divnonan_input_7d():
    fact = DivNoNanFactory((128, 2, 4, 1, 11, 5, 4), (128, 2, 4, 1, 11, 5, 4), dtypex=np.float32,
                           dtypey=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:divnonan算子测试，input_y为全0矩阵,检查结果是否为0
'''


def test_divnonan_input2_0():
    fact = DivNoNanFactory((128, 2, 4), (128, 2, 4), dtypex=np.float32, dtypey=np.float32)
    fact.inputy = np.zeros((128, 2, 4)).astype(np.float32)
    out = fact.forward_mindspore_impl()
    allclose_nparray(np.zeros((128, 2, 4)), out, 0, 0)


'''
TEST_SUMMARY:divnonan算子测试，input_y = True,检查结果是否等于input_x
'''


def test_divnonan_input2_bool():
    inputx = np.random.randn(*(8, 32)).astype(np.int32)
    divnonan = ops.DivNoNan()
    out = divnonan(Tensor(inputx), True).asnumpy()
    allclose_nparray(inputx, out, 0, 0)


'''
TEST_SUMMARY:divnonan算子测试，inputx=0,检查结果是否为全0矩阵
'''


def test_divnonan_inputx_0():
    inputy = np.random.randn(*(8, 32)).astype(np.float16)
    divnonan = ops.DivNoNan()
    out = divnonan(0, Tensor(inputy)).asnumpy()
    allclose_nparray(np.zeros((8, 32)), out, 0, 0)


'''
TEST_SUMMARY:divnonan算子异常测试，inputx,inputy都是number
'''


def test_divnonan_input_2_number():
    divnonan = ops.DivNoNan()
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        divnonan(0, 2.3).asnumpy()


'''
TEST_SUMMARY:divnonan算子异常测试，input2=list
'''


def test_divnonan_input2_list():
    divnonan = ops.DivNoNan()
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        divnonan(Tensor([5, 8, 10], mindspore.float32),
                 list(np.array([1, 3, 6]).astype(np.float32)))


'''
TEST_SUMMARY:divnonan算子异常测试，input1=tuple
'''


def test_divnonan_input1_tuple():
    divnonan = ops.DivNoNan()
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        divnonan(tuple(np.array([1, 3, 6]).astype(np.float32)),
                 Tensor([5, 8, 10], mindspore.float32))


'''
TEST_SUMMARY:divnonan算子异常测试，dtype=float64
'''


def test_divnonan_dtype_float64():
    fact = DivNoNanFactory((4, 4), (4, 4), dtypex=np.float64, dtypey=np.float64)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:divnonan算子异常测试，广播失败
'''


def test_divnonan_broadcast_error():
    fact = DivNoNanFactory((4, 2), (4, 4), dtypex=np.float32, dtypey=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

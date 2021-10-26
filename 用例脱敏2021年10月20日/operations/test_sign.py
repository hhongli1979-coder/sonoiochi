from ..share.ops.primitive.sign_ops import SignFactory
from ..share.meta import AnyNetFactory
import numpy as np
from ..share.ops.primitive.sign_ops import Sign
from mindspore import Tensor
import torch
import pytest

'''
TEST_SUMMARY:sign算子正反向测试，inputa_shape=(128, 64, 1, 1), data type is float32
'''


def test_sign_input_128x64x1x1_fp32():
    fact = SignFactory(input_shape=(128, 64, 1, 1))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sign算子正反向测试，inputa_shape=(128, 1024, 64), data type is float16
'''


def test_sign_input_128x1024x64_fp16():
    fact = SignFactory(input_shape=(128, 1024, 64), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sign算子正反向测试，inputa_shape=(64, 3125), data type is float32
'''


def test_sign_input_64x3125_fp32():
    fact = SignFactory(input_shape=(64, 3125))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sign算子正反向测试，inputa_shape=(64, ), data type is float16
'''


def test_sign_input_64_fp16():
    fact = SignFactory(input_shape=(64,), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sign算子正常测试, input is zeros, input shape=(2, 3)
'''


def test_sign_input_is_zeros_2_3():
    input_data = np.zeros((2, 3), dtype=np.float32)

    input1 = Tensor(input_data)
    net = Sign()
    fact = AnyNetFactory(net=net)
    output_act = fact(input1).asnumpy()

    input2 = torch.from_numpy(input_data.copy().astype(np.float32))
    output_exp = torch.sign(input2).numpy()
    assert np.allclose(output_exp, output_act, 0, 0)


'''
TEST_SUMMARY:sign算子正常测试, The inputs value includes zero, positive and negative number
'''


def test_sign_input_is_zero_positive_negative():
    input_data = np.array([[1, 0.0, -1], [-3.0, 0.0, 3]], dtype=np.float32)

    input1 = Tensor(input_data)
    net = Sign()
    fact = AnyNetFactory(net=net)
    output_act = fact(input1).asnumpy()

    input2 = torch.from_numpy(input_data.copy().astype(np.float32))
    output_exp = torch.sign(input2).numpy()
    assert np.allclose(output_exp, output_act, 0, 0)


'''
TEST_SUMMARY:sign算子异常测试, input is None、string、int 、 float 、tuple 、 list
'''


def test_sign_exception_input_type():
    input_data = None
    net = Sign()
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = 'str'
    net = Sign()
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = 1
    net = Sign()
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = 1.00
    net = Sign()
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = ((1.0, 2.0, 3.0, 4.0), (1.0, 2.0, 3.0, 4.0))
    net = Sign()
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)

    input_data = [[1, 2, 3, 4], [1, 2, 3, 4]]
    net = Sign()
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_data)


'''
TEST_SUMMARY:sign算子正常测试，inputa_shape=5d-7d, data type is float32,float16,int32,
torch反向不支持int32
'''


def test_sign_input_5d_7d_float32_float16_int32():
    fact = SignFactory(input_shape=(128, 64, 1, 1, 2), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SignFactory(input_shape=(128, 64, 1, 1, 2, 3))
    fact.forward_cmp()
    fact.grad_cmp()

    fact = SignFactory(input_shape=(128, 64, 1, 1, 2, 4, 6), dtype=np.int32)
    fact.forward_cmp()
    fact.grad_mindspore_impl()


'''
TEST_SUMMARY:sign算子正反向测试，inputa shape=(128, 64, 1, 1, 2), data type is float64
'''


# 忽略 Ascend 环境
def test_sign_input_128x64x1x1x2_fp64():
    fact = SignFactory(input_shape=(128, 64, 1, 1, 2), dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sign算子正反向测试，inputa shape=(128, 64, 1, 1, 2), data type is int16
'''


# 忽略 Ascend GPU 环境
def test_sign_input_128x64x1x1x2_int16():
    fact = SignFactory(input_shape=(128, 64, 1, 1, 2), dtype=np.int16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sign算子异常测试，inputa dtype  should be in Tensor[float16],Tensor[float32],Tensor[int32]
'''


def test_sign_exception_input_dtype():
    fact = SignFactory(input_shape=(128, 64, 1, 1, 2), dtype=np.uint8)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SignFactory(input_shape=(128, 64, 1, 1, 2), dtype=np.uint32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = SignFactory(input_shape=(128, 64, 1, 1, 2), dtype=np.bool)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

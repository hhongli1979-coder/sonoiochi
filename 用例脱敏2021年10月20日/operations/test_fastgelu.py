from ..share.ops.nn.fastgelu_ops import FastGeLUFactory
import numpy as np
import pytest
from ..share.ops.nn.fastgelu_ops import FastGeLU
from ..share.meta import AnyNetFactory

'''
TEST_SUMMARY:
Test op fastgelu:input_shape (3x3), fp16
'''


def test_fastgelu_input_3_3_fp32():
    fact = FastGeLUFactory(input_shape=(3, 3))
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
Test op fastgelu:input_shape 1d, fp16
'''


def test_fastgelu_input_1d_fp16():
    fact = FastGeLUFactory(input_shape=(3,), dtype=np.float16)
    fact.loss = 0.002
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
Test op fastgelu:input_shape 3d, fp32
'''


def test_fastgelu_input_3d_fp32():
    fact = FastGeLUFactory(input_shape=(3, 2, 6), dtype=np.float32)
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
Test op fastgelu:input_shape 4d, fp32
'''


def test_fastgelu_input_4d_fp32():
    fact = FastGeLUFactory(input_shape=(2, 2, 6, 4), dtype=np.float32)
    fact.loss = 0.005

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
Test op fastgelu:input_shape 5d, fp16
'''


def test_fastgelu_input_5d_fp16():
    fact = FastGeLUFactory(input_shape=(2, 2, 6, 3, 4), dtype=np.float16)
    fact.loss = 0.005

    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
Test op fastgelu:input_shape 6d, fp32
'''


def test_fastgelu_input_6d_fp32():
    fact = FastGeLUFactory(input_shape=(2, 2, 8, 3, 4, 10), dtype=np.float32)
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
Test op fastgelu:input_shape 7d, fp32
'''


def test_fastgelu_input_7d_fp32():
    fact = FastGeLUFactory(input_shape=(2, 2, 8, 3, 4, 10, 1), dtype=np.float32)
    fact.loss = 0.005
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:
Test op fastgelu:input_data dtype float64, int16, unit16
the type of input_data should be subclass of Tensor[Float16], Tensor[Float32]
'''


def test_fastgelu_input_dtype_fp64_int16_uint16():
    fact = FastGeLUFactory(input_shape=(3, 3), dtype=np.float64)
    with pytest.raises(TypeError):
        fact.grad_mindspore_impl()

    fact = FastGeLUFactory(input_shape=(3, 3), dtype=np.int16)
    with pytest.raises(TypeError):
        fact.grad_mindspore_impl()

    fact = FastGeLUFactory(input_shape=(3, 3), dtype=np.uint16)
    with pytest.raises(TypeError):
        fact.grad_mindspore_impl()


'''
TEST_SUMMARY:
Test op fastgelu:input_data not tensor

'''


def test_fastgelu_input_not_tensor():
    input_x = np.array([[-1.0, 4.0, -8.0], [2.0, -5.0, 9.0]]).astype(np.float32)
    fast_gelu = FastGeLU()
    fact = AnyNetFactory(fast_gelu)
    with pytest.raises(TypeError):
        fact(input_x)

    input_x = [1, 2, 3]
    fast_gelu = FastGeLU()
    fact = AnyNetFactory(fast_gelu)
    with pytest.raises(TypeError):
        fact(input_x)

    input_x = (1, 2, 3)
    fast_gelu = FastGeLU()
    fact = AnyNetFactory(fast_gelu)
    with pytest.raises(TypeError):
        fact(input_x)

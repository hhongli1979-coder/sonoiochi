from ..share.meta import AnyNetFactory
from ..share.ops.primitive.logsoftmax_ops import LogSoftmaxFactory
from ..share.ops.primitive.logsoftmax_ops import LogSoftmax
import numpy as np
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY: test operator logsoftmax, input 16*2, axis=-1
'''


def test_logsoftmax_input_16x2_axis_neg1():
    fact = LogSoftmaxFactory(input_shape=(16, 2), axis=-1)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator logsoftmax, input 32, axis=0
'''


def test_logsoftmax_input_32_axis_0():
    fact = LogSoftmaxFactory(input_shape=(32,), axis=0)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator logsoftmax, input 3d-7d
'''


def test_logsoftmax_input_3d_7d():
    fact = LogSoftmaxFactory(input_shape=(32, 64, 128), axis=2, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = LogSoftmaxFactory(input_shape=(32, 64, 32, 16), axis=3, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = LogSoftmaxFactory(input_shape=(2, 4, 8, 16, 8), axis=-5, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = LogSoftmaxFactory(input_shape=(2, 4, 8, 16, 8, 4), axis=0, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    fact = LogSoftmaxFactory(input_shape=(2, 4, 8, 16, 8, 4), axis=-1, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: test operator logsoftmax, input dtype error
'''


def test_logsoftmax_input_dtype_error():
    fact = LogSoftmaxFactory(input_shape=(4, 8), axis=-1, dtype=np.int32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

    fact = LogSoftmaxFactory(input_shape=(4, 8), axis=-1, dtype=np.uint32)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

    fact = LogSoftmaxFactory(input_shape=(4, 8), axis=-1, dtype=np.bool)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator logsoftmax, input int
'''


def test_logsoftmax_input_int():
    input_me = 8
    net = LogSoftmax(axis=-1)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_me)


'''
TEST_SUMMARY: test operator logsoftmax, input float
'''


def test_logsoftmax_input_float():
    input_me = 0.001
    net = LogSoftmax(axis=-1)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_me)


'''
TEST_SUMMARY: test operator logsoftmax, axix range [-dim, dim)
'''


def test_logsoftmax_input_3x3_axis_3():
    fact = LogSoftmaxFactory(input_shape=(3, 3), axis=3)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator logsoftmax, axix range [-dim, dim)
'''


def test_logsoftmax_input_3x3_axis_neg4():
    fact = LogSoftmaxFactory(input_shape=(3, 3), axis=-4)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator logsoftmax, axix float
'''


def test_logsoftmax_axis_float():
    with pytest.raises(TypeError):
        LogSoftmax(axis=0.01)


'''
TEST_SUMMARY: test operator logsoftmax, two inputs
'''


def test_logsoftmax_two_input():
    input1 = np.random.randn(2, 3, 3).astype(np.float32)
    input2 = np.random.randn(2, 3, 3).astype(np.float32)
    input1_me = Tensor(input1)
    input2_me = Tensor(input2)
    net = LogSoftmax(axis=-1)
    with pytest.raises(Exception):
        net(input1_me, input2_me)


'''
TEST_SUMMARY: test operator logsoftmax, input has np.inf
'''


def test_logsoftmax_input_inf_axis_neg1():
    inputa = np.array([[np.inf, 2, 3], [4, 5, np.inf]]).astype(np.float32)
    fact = LogSoftmaxFactory(input_shape=(2, 3), axis=-1, dtype=np.float32)
    fact.input_np = inputa
    fact.forward_mindspore_impl()


'''
TEST_SUMMARY: test operator logsoftmax, input has np.nan
'''


def test_logsoftmax_input_nan_axis_neg1():
    inputb = np.array([[np.nan, 2, 3], [4, 5, np.nan]]).astype(np.float32)
    fact = LogSoftmaxFactory(input_shape=(2, 3), axis=-1, dtype=np.float32)
    fact.input_np = inputb
    fact.forward_cmp()

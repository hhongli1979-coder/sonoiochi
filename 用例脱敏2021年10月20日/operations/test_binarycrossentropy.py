from ..share.ops.primitive.binarycrossentropy_ops import BinaryCrossEntropyFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.binarycrossentropy_ops import BinaryCrossEntropy
from ..share.utils import allclose_nparray
import mindspore.ops.operations as op
from mindspore import Tensor
import numpy as np
import pytest

'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(2,), dtype=fp32
'''


def test_binarycrossentropy_input_2():
    fact = BinaryCrossEntropyFactory(input_shape=(2,), weight=(2,), reduction='none')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,), dtype=fp32
'''


def test_binarycrossentropy_input_32():
    fact = BinaryCrossEntropyFactory(input_shape=(32,), weight=(32,), reduction='none')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(256,), dtype=fp32
'''


def test_binarycrossentropy_input_256():
    fact = BinaryCrossEntropyFactory(input_shape=(256,), weight=(256,), reduction='none')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,32), dtype=fp32
'''


def test_binarycrossentropy_input_32x32():
    fact = BinaryCrossEntropyFactory(input_shape=(32, 32), weight=(32, 32), reduction='none')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32, 2), dtype=fp32
'''


def test_binarycrossentropy_input_256x256x256():
    fact = BinaryCrossEntropyFactory(input_shape=(256, 256, 256), weight=(256, 256, 256),
                                     reduction='none')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,16,2,8), dtype=fp32
'''


def test_binarycrossentropy_input_32x16x2x8():
    fact = BinaryCrossEntropyFactory(input_shape=(32, 16, 2, 8), weight=(32, 16, 2, 8),
                                     reduction='none')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,32,32,32,32), dtype=fp32
'''


def test_binarycrossentropy_input_32x32x32x32x32():
    fact = BinaryCrossEntropyFactory(input_shape=(32, 32, 32, 32, 32), weight=(32, 32, 32, 32, 32),
                                     reduction='none')
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,16,2,8), dtype=fp16, reduction='none'
'''


# 忽略 GPU 环境
def test_binarycrossentropy_input_32x16x2x8_fp16_reduction_none():
    fact = BinaryCrossEntropyFactory(input_shape=(32, 16, 2, 8), weight=(32, 16, 2, 8),
                                     reduction='none', dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,16,2,8), dtype=fp16, reduction='mean'
'''


# 忽略 Ascend 、GPU 环境
def test_binarycrossentropy_input_32x16x2x8_fp16_reduction_mean():
    fact = BinaryCrossEntropyFactory(input_shape=(32, 16, 2, 8), weight=(32, 16, 2, 8),
                                     reduction='mean', dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(3,6,2,8), dtype=fp16, reduction='sum'
'''


# 忽略 Ascend 、GPU 环境
def test_binarycrossentropy_input_3x6x2x8_fp16_reduction_sum():
    fact = BinaryCrossEntropyFactory(input_shape=(3, 6, 2, 8), weight=(3, 6, 2, 8), reduction='sum',
                                     dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape 5d-7d, dtype fp16/32
'''


# 忽略 Ascend 、GPU 环境
def test_binarycrossentropy_input_5d_7d():
    fact = BinaryCrossEntropyFactory(input_shape=(2, 4, 8, 16, 8), weight=(2, 4, 8, 16, 8),
                                     dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()
    fact = BinaryCrossEntropyFactory(input_shape=(2, 4, 8, 16, 8, 4), weight=(2, 4, 8, 16, 8, 4),
                                     dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()
    fact = BinaryCrossEntropyFactory(input_shape=(2, 4, 8, 16, 8, 4, 2),
                                     weight=(2, 4, 8, 16, 8, 4, 2), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,16,2,8), dtype=fp32, reduction='sum'
'''


# 忽略 GPU 环境
def test_binarycrossentropy_input_128x64x56x56_reduction_mean():
    fact = BinaryCrossEntropyFactory(input_shape=(128, 64, 56, 56), weight=(128, 64, 56, 56))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(1024,81), weight=None
'''


# 忽略 GPU 环境
def test_binarycrossentropy_input_1024x81_weight_none():
    fact = BinaryCrossEntropyFactory(input_shape=(1024, 81))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(32,16,2,8), weight=None
'''


# 忽略 GPU 环境
def test_binarycrossentropy_input_32x16x2x8_weight_none():
    fact = BinaryCrossEntropyFactory(input_shape=(32, 16, 2, 8))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:binarycrossentropy算子正反向测试, input_shape=(64,64,56,56), weight=None pytorch在cpu上的计算有误差
'''


# 忽略 GPU 环境
def test_binarycrossentropy_input_64x64x56x56_weight_none():
    fact = BinaryCrossEntropyFactory(input_shape=(64, 64, 56, 56))
    fact.loss = 0.01
    fact.forward_cmp()
    fact.grad_cmp()


'''
TESTEST_SUMMARY:binarycrossentropy算子默认值测试, input_shape=(32,16,2,8) reduction default
'''


# 忽略 GPU 环境
def test_binarycrossentropy_input_32x16x2x8_reduction_default():
    input_x = Tensor(np.random.random((32, 16, 2, 8)).astype(np.float16))
    input_y = Tensor(np.random.randn(32, 16, 2, 8).astype(np.float16))
    weight = Tensor(np.random.randn(32, 16, 2, 8).astype(np.float16))
    net1 = BinaryCrossEntropy(reduction='mean', weight=weight)
    fact1 = AnyNetFactory(net1)
    out1 = fact1(input_x, input_y)

    net2 = op.BinaryCrossEntropy()
    fact2 = AnyNetFactory(net2)
    out2 = fact2(input_x, input_y, weight)
    allclose_nparray(out1.asnumpy(), out2.asnumpy(), 0.0, 0.0)


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_shape=(32,16,2,8), reduction='a'
'''


def test_binarycrossentropy_reduction_str():
    with pytest.raises(ValueError):
        BinaryCrossEntropy(reduction='a')


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_shape=(32,16,2,8), reduction=0
'''


def test_binarycrossentropy_reduction_int():
    with pytest.raises(ValueError):
        BinaryCrossEntropy(reduction=0)


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_shape=(32,16,2,8), reduction bool
'''


def test_binarycrossentropy_reduction_bool():
    with pytest.raises(ValueError):
        BinaryCrossEntropy(reduction=True)


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input and weight shape not same
'''


def test_binarycrossentropy_input_weight_not_same():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float16)
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float16)
    weight = np.random.randn(4, 6, 2, 8).astype(np.float16)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(ValueError):
        fact(Tensor(input_x), Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input and weight dtype not same
'''


def test_binarycrossentropy_input_weight_not_dtype():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float16)
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float16)
    weight = np.random.randn(32, 16, 2, 8).astype(np.float32)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_x), Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_x and input_y dtype not same
'''


def test_binarycrossentropy_input_not_same_dtype():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float16)
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float32)
    weight = np.random.randn(32, 16, 2, 8).astype(np.float16)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_x), Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_x and input_y shape not same
'''


def test_binarycrossentropy_input_x_input_y_not_same_shape():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float16)
    input_y = np.random.randn(4, 6, 2, 8).astype(np.float16)
    weight = np.random.randn(32, 16, 2, 8).astype(np.float16)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(ValueError):
        fact(Tensor(input_x), Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_shape array
'''


def test_binarycrossentropy_input_x_array():
    input_x = np.array([1.0, 2.1, 3.0])
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float16)
    weight = np.random.randn(32, 16, 2, 8).astype(np.float16)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_x, Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input tuple
'''


def test_binarycrossentropy_input_x_tuple():
    input_x = (1.0, 2.1, 3.0)
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float16)
    weight = np.random.randn(32, 16, 2, 8).astype(np.float16)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_x, Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, weight tuple
'''


def test_binarycrossentropy_weight_tuple():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float16)
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float16)
    weight = (1.0, 2.1, 3.0)
    net = BinaryCrossEntropy(reduction='mean', weight=weight)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_x, Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_shape array
'''


def test_binarycrossentropy_weight_array():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float16)
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float16)
    weight = np.array([1.0, 2.1, 3.0])
    net = BinaryCrossEntropy(reduction='mean', weight=weight)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_x, Tensor(input_y))


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_y array
'''


def test_binarycrossentropy_input_y_array():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float32)
    input_y = np.array([1.0, 2.1, 3.0])
    weight = np.random.randn(32, 16, 2, 8).astype(np.float32)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_x), input_y)


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, input_y array
'''


def test_binarycrossentropy_input_y_tuple():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float32)
    input_y = (1.0, 2.1, 3.0)
    weight = np.random.randn(32, 16, 2, 8).astype(np.float32)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_x), input_y)


'''
TESTEST_SUMMARY:binarycrossentropy算子异常测试, dtype fp64
'''


def test_binarycrossentropy_dtype_fp64():
    input_x = np.random.random((32, 16, 2, 8)).astype(np.float64)
    input_y = np.random.randn(32, 16, 2, 8).astype(np.float64)
    weight = np.random.randn(32, 16, 2, 8).astype(np.float64)
    net = BinaryCrossEntropy(reduction='mean', weight=Tensor(weight))
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_x), Tensor(input_y))

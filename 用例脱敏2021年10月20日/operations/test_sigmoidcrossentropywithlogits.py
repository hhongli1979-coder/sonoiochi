from ..share.ops.primitive.sigmoidcrossentropywithlogits_ops import \
    SigmoidCrossEntropyWithLogitsFactory
from ..share.meta import AnyNetFactory
import numpy as np
import pytest
import mindspore.ops.operations as op
from mindspore import Tensor

'''
TEST_SUMMARY:SigmoidCrossEntropyWithLogitsFactory算子测试，input_shape=(242500, 2)
'''


def test_sigmoidcrossentropywithlogits_input_242500x2():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:SigmoidCrossEntropyWithLogitsFactory算子测试，input_shape=(24250,)
'''


def test_sigmoidcrossentropywithlogits_input_24250():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(24250,), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:SigmoidCrossEntropyWithLogitsFactory算子测试，input_shape=(24250, 2, 10)
'''


def test_sigmoidcrossentropywithlogits_input_24250x2x10():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(24250, 2, 10), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:SigmoidCrossEntropyWithLogitsFactory算子测试，input_shape=(24250, 2, 2, 2)
'''


def test_sigmoidcrossentropywithlogits_input_24250x2x2x2():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(24250, 2, 2, 2), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:SigmoidCrossEntropyWithLogitsFactory算子测试，input_shape=(128, 16, 16, 16, 5)
'''


def test_sigmoidcrossentropywithlogits_input_128x16x16x16x5():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(128, 16, 16, 16, 5), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sigmoidcrossentropywithlogits算子测试，input fp64 for cpu
'''


# 忽略 Ascend 环境
def test_sigmoidcrossentropywithlogits_input_float64_for_cpu_gpu():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:sigmoidcrossentropywithlogits算子测试，input dtype not supported fp64 for ascend
'''


def test_sigmoidcrossentropywithlogits_input_float64_for_ascend():
    fact_float64 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.float64)
    with pytest.raises(Exception):
        fact_float64.forward_mindspore_impl()


'''
TEST_SUMMARY:sigmoidcrossentropywithlogits算子测试，input dtype not supported
'''


def test_sigmoidcrossentropywithlogits_input_dtype_not_support():
    fact_int8 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.int8)
    with pytest.raises(Exception):
        fact_int8.forward_mindspore_impl()

    fact_int16 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.int16)
    with pytest.raises(Exception):
        fact_int16.forward_mindspore_impl()

    fact_int32 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.int32)
    with pytest.raises(Exception):
        fact_int32.forward_mindspore_impl()

    fact_int64 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.int64)
    with pytest.raises(Exception):
        fact_int64.forward_mindspore_impl()

    fact_uint8 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.uint8)
    with pytest.raises(Exception):
        fact_uint8.forward_mindspore_impl()

    fact_uint16 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.uint16)
    with pytest.raises(Exception):
        fact_uint16.forward_mindspore_impl()

    fact_uint32 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.uint32)
    with pytest.raises(Exception):
        fact_uint32.forward_mindspore_impl()

    fact_uint64 = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.uint64)
    with pytest.raises(Exception):
        fact_uint64.forward_mindspore_impl()

    fact_bool = SigmoidCrossEntropyWithLogitsFactory(input_shape=(242500, 2), dtype=np.bool)
    with pytest.raises(TypeError):
        fact_bool.forward_mindspore_impl()


'''
TEST_SUMMARY:sigmoidcrossentropywithlogits算子测试，input logits:ndarry labels:Tensor
'''


def test_sigmoidcrossentropywithlogits_input_logits_ndarry():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(24250, 2), dtype=np.float16)
    sigmoid = op.SigmoidCrossEntropyWithLogits()
    net = AnyNetFactory(net=sigmoid)
    with pytest.raises(TypeError):
        net(fact.logits, Tensor(fact.labels))


'''
TEST_SUMMARY:sigmoidcrossentropywithlogits算子测试，input logits:Tensor labels:ndarry
'''


def test_sigmoidcrossentropywithlogits_input_labels_ndarry():
    fact = SigmoidCrossEntropyWithLogitsFactory(input_shape=(24250, 2), dtype=np.float16)
    sigmoid = op.SigmoidCrossEntropyWithLogits()
    net = AnyNetFactory(net=sigmoid)
    with pytest.raises(TypeError):
        net(Tensor(fact.logits), fact.labels)

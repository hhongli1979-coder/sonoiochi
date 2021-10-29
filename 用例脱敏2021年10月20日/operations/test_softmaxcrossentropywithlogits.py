from ..share.ops.nn.softmaxcrossentropywithlogits_ops import SoftmaxCrossEntropyWithLogitsFactory
from ..share.meta import AnyNetFactory
from ..share.ops.nn.softmaxcrossentropywithlogits_ops import SoftmaxCrossEntropyWithLogits
from mindspore.common.tensor import Tensor
import numpy as np
import pytest

'''
TEST_SUMMARY:softmax算子正反向测试, input_shape=(4, 10), dtype=fp16
'''


def test_softmaxcrossentropywithlogits_input_4x10():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(4, 10))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:softmax算子正反向测试, input_shape=(10, 3), dtype=fp16
'''


def test_softmaxcrossentropywithlogits_input_10x3():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(10, 3))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:softmax算子正反向测试, input_shape=(1024, 81), dtype=fp16
'''


def test_softmaxcrossentropywithlogits_input_1024x81():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(1024, 81))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:算子正反向测试, input_shape=(32, 2), dtype=fp16
'''


def test_softmaxcrossentropywithlogits_input_32x2():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(32, 2))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:算子正反向测试, input_shape=(32, 2), dtype=fp32
'''


def test_softmaxcrossentropywithlogits_input_32x2_fp32():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(32, 2), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:算子正反向测试, input_shape=(1024, 81), dtype=fp32
'''


def test_softmaxcrossentropywithlogits_input_1024x81_fp32():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(1024, 81), dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:softmax算子正反向测试, input_shape=(1024, 81), dtype=fp32, sparse=True
'''


def test_softmaxcrossentropywithlogits_input_1024x81_sparse_true():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(1024, 81), dtype=np.float32,
                                                sparse=True)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:算子正反向测试, input_shape=(32, 2), dtype=fp16, reduction="mean"
'''


def test_softmaxcrossentropywithlogits_input_32x2_reduction_mean():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(1024, 81), reduction="mean")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:算子正反向测试, input_shape=(32, 2), dtype=fp16, reduction="sum"
'''


def test_softmaxcrossentropywithlogits_input_32x2_reduction_sum():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(1024, 81), reduction="sum")
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:算子正反向测试, input_shape=(32, 2, 2), dtype=fp16 
'''


def test_softmaxcrossentropywithlogits_input_32x2x2():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(32, 2, 2))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:算子正反向测试, input_shape=(2,), dtype=fp16 
'''


def test_softmaxcrossentropywithlogits_input_2():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(2,))
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:算子正反向测试, logits is not tensor, dtype=fp16 
'''


def test_softmaxcrossentropywithlogits_logits_list():
    logits = [1, ]
    labels = Tensor([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
    net = SoftmaxCrossEntropyWithLogits()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(logits, labels)


'''
TEST_SUMMARY:算子正反向测试, labels is not tensor, dtype=fp16 
'''


def test_softmaxcrossentropywithlogits_labels_list():
    logits = Tensor([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]])
    labels = [1, ]
    net = SoftmaxCrossEntropyWithLogits()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(logits, labels)


'''
TEST_SUMMARY:算子正反向测试, logits与labels dtype不同
'''


def test_softmaxcrossentropywithlogits_logits_labels_dif_dtype():
    logits = Tensor(np.random.randint(1, size=(2, 2)).astype(np.float32))
    labels = Tensor(np.random.randint(1, size=(2,)).astype(np.float16))
    net = SoftmaxCrossEntropyWithLogits()
    fact = AnyNetFactory(net=net)
    with pytest.raises(TypeError):
        fact(logits, labels)


'''
TEST_SUMMARY:算子正反向测试, dtype=float8
'''


def test_softmaxcrossentropywithlogits_dtype_float64():
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(2, 2), dtype=np.float64)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:算子正反向测试, sparse is bool, but got "1", 1, (0.1,), [0.1], None
'''


@pytest.mark.parametrize("sparse", ["1", 1, (0.1,), [0.1], None])
def test_softmaxcrossentropywithlogits_sparse_test(sparse):
    fact = SoftmaxCrossEntropyWithLogitsFactory(input_shape=(2, 2), dtype=np.float64, sparse=sparse)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()

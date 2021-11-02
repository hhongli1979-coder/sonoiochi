from ..share.ops.primitive.topk_ops import TopK
from ..share.ops.primitive.topk_ops import TopKFactory
from ..share.meta import AnyNetFactory
from mindspore import Tensor
import numpy as np
import pytest

'''
TEST_SUMMARY:topk算子测试，input_shape=[200000], k=2000, sorted=True
'''


def test_topk_forward_input_200000_k_2000():
    fact = TopKFactory(input_shape=[200000], k=200, sorted=True)
    fact.loss = 0.001
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=[200000], k=2000, sorted=False
'''


def test_topk_forward_input_200000_k_200_sorted_false():
    fact = TopKFactory(input_shape=(1024, 8), k=8, sorted=False)
    fact.loss = 0.001
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(2, 256, 8), k=8, sorted=True
'''


def test_topk_forward_input_2x256x8_k_2000():
    fact = TopKFactory(input_shape=(2, 256, 8), k=8, sorted=True)
    fact.loss = 0.001
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(2, 256, 8, 4), k=4, sorted=True
'''


def test_topk_forward_input_2x256x8x4_k_4():
    fact = TopKFactory(input_shape=(2, 256, 8, 4), k=4, sorted=True)
    fact.loss = 0.001
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(2, 256, 8, 4, 8), k=8, sorted=True
'''


def test_topk_forward_input_2x256x8x4x8_k_8():
    fact = TopKFactory(input_shape=(2, 256, 8, 4, 8), k=8, sorted=True)
    fact.loss = 0.001
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(2, 256, 8, 4, 8, 16), k=16, sorted=True
'''


def test_topk_forward_input_2x128x8x4x8x16_k_16():
    fact = TopKFactory(input_shape=(2, 128, 8, 4, 8, 16), k=16, sorted=True)
    fact.loss = 0.001
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(2, 256, 8, 4, 8, 16, 4), k=4, sorted=True
'''


def test_topk_forward_input_2x64x8x4x8x16x4_k_4():
    fact = TopKFactory(input_shape=(2, 64, 8, 4, 8, 16, 4), k=4, sorted=True)
    fact.loss = 0.001
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=[1440], k=720, sorted=True
'''


def test_topk_forward_input_1440_k_720():
    fact = TopKFactory(input_shape=[1440], k=720, sorted=True)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=[5760], k=2000, sorted=True
'''


def test_topk_forward_input_5760_k_2000():
    fact = TopKFactory(input_shape=[5760], k=2000, sorted=True)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(8, 8732), k=int(8732), sorted=True, dtype=np.float32
'''


def test_topk_forward_fp32_8_8732_k_int8732():
    fact = TopKFactory(input_shape=(8, 8732), k=int(8732), sorted=True, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(8, 8732), k=int(8732), sorted=True, dtype=np.float16
'''


def test_topk_forward_fp16_8_8732_k_int8732():
    fact = TopKFactory(input_shape=(8, 8732), k=int(8732), sorted=True, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(8, 8732), k=int(8732), sorted=True, dtype=np.int32
'''


def test_topk_forward_int32_8_8732_k_int8732():
    fact = TopKFactory(input_shape=(8, 8732), k=int(8732), sorted=True, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=[5760], k=2000, sorted=True
'''


def test_topk_input_10240_k_2000():
    fact = TopKFactory(input_shape=[10240], k=2000, sorted=True)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:topk算子测试，input_shape=(8, 8732), k=int(8732), sorted=int
'''


def test_topk_forward_8_8732_sorted_int():
    with pytest.raises(TypeError):
        TopK(k=int(8732), sorted=3)


'''
TEST_SUMMARY:topk算子测试，input_shape=5, k=str, sorted=True
'''


def test_topk_forward_8_8732_k_str():
    input_shape = (8, 8732)
    inputs = np.random.rand(*input_shape).astype(np.float16)
    net = TopK(k='0', sorted=True)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(inputs))


'''
TEST_SUMMARY:topk算子测试，input_shape=(8, [8732,2],[2,3]), k=int(8732), sorted=True
'''


def test_topk_forward_input_list():
    inputs = [8, [8732, 2], [2, 3]]
    net = TopK(k=1, sorted=True)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(inputs)


'''
TEST_SUMMARY:topk算子测试，input_shape=[1440], k=2000, sorted=True
'''


def test_topk_forward_input_1440_k_2000():
    fact = TopKFactory(input_shape=[1440], k=2000, sorted=True)
    with pytest.raises(RuntimeError):
        fact.forward_mindspore_impl()

from ..share.ops.primitive import SelectFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.select_ops import Select
from ..share.utils import allclose_nparray
from mindspore.common.tensor import Tensor
import numpy as np
import pytest
import random

'''
TEST_SUMMARY:select算子测试，shape (1024, ), cond_idx=0.5
'''


def test_select_shape_1024():
    input_cond = np.random.rand(1024, )
    inputa = np.random.randn(1024, ).astype(np.float32)
    inputb = np.random.randn(1024, ).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb, cond_idx=0.5)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape (2, 2), cond_idx=5
'''


def test_select_forward_input_2_2():
    input_cond = np.random.rand(2, 2)
    inputa = np.random.randn(2, 2).astype(np.float32)
    inputb = np.random.randn(2, 2).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape (3, 3, 3, 3), cond_idx=5
'''


def test_select_forward_input_3_3_3_3():
    input_cond = np.random.rand(3, 3, 3, 3)
    inputa = np.random.randn(3, 3, 3, 3).astype(np.float32)
    inputb = np.random.randn(3, 3, 3, 3).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape (64, 128, 768), cond_idx=5
'''


def test_select_forward_input_64_128_768():
    input_cond = np.random.rand(64, 128, 768)
    inputa = np.random.randn(64, 128, 768).astype(np.float32)
    inputb = np.random.randn(64, 128, 768).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape 5d-7d
'''


# 忽略 CPU GPU 环境
def test_select_input_5d_7d():
    input_cond = np.random.rand(3, 13, 8, 22, 3)
    inputa = np.random.randn(3, 13, 8, 22, 3).astype(np.float16)
    inputb = np.random.randn(3, 13, 8, 22, 3).astype(np.float16)
    fact = SelectFactory(input_cond, inputa, inputb, cond_idx=0.5, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()

    input_cond = np.random.rand(3, 13, 8, 22, 3)
    inputa = np.random.randn(3, 13, 8, 22, 3).astype(np.int32)
    inputb = np.random.randn(3, 13, 8, 22, 3).astype(np.int32)
    fact = SelectFactory(input_cond, inputa, inputb, cond_idx=5, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()

    input_cond = np.random.rand(3, 13, 8, 22, 3)
    inputa = np.random.randn(3, 13, 8, 22, 3).astype(np.uint8)
    inputb = np.random.randn(3, 13, 8, 22, 3).astype(np.uint8)
    fact = SelectFactory(input_cond, inputa, inputb, cond_idx=5, dtype=np.uint8)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，input_cond shape (-127, 128), input a/b shape (1), cond_idx=5
'''


def test_select_forward_input_scalar_tensor_tensor():
    input_cond = random.uniform(-127, 128)
    input_cond = np.array(input_cond).astype(np.float32)
    inputa = np.random.randn(1).astype(np.float32)
    inputb = np.random.randn(1).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (1), input a shape (-127, 128), b shape (1), cond_idx=5
'''


def test_select_forward_input_tensor_scalar_tensor():
    input_cond = np.random.randn(1).astype(np.float32)
    inputa = random.uniform(-127, 128)
    inputa = np.array(inputa).astype(np.float32)
    inputb = np.random.randn(1).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (1), input a shape (1), b shape (-127, 128), cond_idx=5
'''


def test_select_forward_input_tensor_tensor_scalar():
    input_cond = np.random.randn(1).astype(np.float32)
    inputa = np.random.randn(1).astype(np.float32)
    inputb = random.uniform(-127, 128)
    inputb = np.array(inputb).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (-127, 128), input a shape (1), b shape (-127, 128), cond_idx=5
'''


def test_select_forward_input_scalar_tensor_scalar():
    input_cond = random.uniform(-127, 128)
    input_cond = np.array(input_cond).astype(np.float32)
    inputa = np.random.randn(1).astype(np.float32)
    inputb = random.uniform(-127, 128)
    inputb = np.array(inputb).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (1), input a shape (-127, 128), b shape (-127, 128), cond_idx=5
'''


def test_select_forward_input_tensor_scalar_scalar():
    input_cond = np.random.randn(1).astype(np.float32)
    inputa = random.uniform(-127, 128)
    inputa = np.array(inputa).astype(np.float32)
    inputb = random.uniform(-127, 128)
    inputb = np.array(inputb).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (-127, 128), input a shape (-127, 128), b shape (1), cond_idx=5
'''


def test_select_forward_input_scalar_scalar_tensor():
    input_cond = random.uniform(-127, 128)
    input_cond = np.array(input_cond).astype(np.float32)
    inputa = random.uniform(-127, 128)
    inputa = np.array(inputa).astype(np.float32)
    inputb = np.random.randn(1).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (2, 3), input a shape (2, 4), b shape (2, 4), cond_idx=5
'''


def test_select_forward_input_2dtensor_b_a_a():
    input_cond = np.random.randn(2, 3).astype(np.float32)
    inputa = np.random.randn(2, 4).astype(np.float32)
    inputb = np.random.randn(2, 4).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (2, 3), input a shape (2, 4), b shape (2, 3), cond_idx=5
'''


def test_select_forward_input_2dtensor_a_b_a():
    input_cond = np.random.randn(2, 3).astype(np.float32)
    inputa = np.random.randn(2, 4).astype(np.float32)
    inputb = np.random.randn(2, 3).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (2, 3), input a shape (2, 3), b shape (1, 3), cond_idx=5
'''


def test_select_forward_input_2dtensor_a_a_b():
    input_cond = np.random.randn(2, 3).astype(np.float32)
    inputa = np.random.randn(2, 3).astype(np.float32)
    inputb = np.random.randn(1, 3).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (2, 2), input a shape (2, 2, 3), b shape (2, 2, 3), cond_idx=5
'''


def test_select_forward_input_tensor_xd_b_a_a():
    input_cond = np.random.randn(2, 2).astype(np.float32)
    inputa = np.random.randn(2, 2, 3).astype(np.float32)
    inputb = np.random.randn(2, 2, 3).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (2, 2, 3), input a shape (2, 2, 2, 1), b shape (2, 2, 3), cond_idx=5
'''


def test_select_forward_input_tensor_xd_a_b_a():
    input_cond = np.random.randn(2, 2, 3).astype(np.float32)
    inputa = np.random.randn(2, 2, 2, 1).astype(np.float32)
    inputb = np.random.randn(2, 2, 3).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape (2, 2, 3), input a shape (2, 2, 3), b shape (2, 2, 3, 3, 2), cond_idx=5
'''


def test_select_forward_input_tensor_xd_a_a_b():
    input_cond = np.random.randn(2, 2, 3).astype(np.float32)
    inputa = np.random.randn(2, 2, 3).astype(np.float32)
    inputb = np.random.randn(2, 2, 3, 3, 2).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape int32(2, 2, 3), input a shape int64(2, 2, 3), b shape float16(2, 2, 3, 3, 2)
'''


def test_select_forward_input_int32():
    input_cond = np.random.randn(2, 2, 3).astype(np.int32)
    inputa = np.random.randn(2, 2, 3).astype(np.int64)
    inputb = np.random.randn(2, 2, 3).astype(np.float16)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape float16(2, 2, 3), input a shape float16(2, 2, 3), b shape int64(2, 2, 3, 3, 2)
'''


def test_select_forward_input_f16_f16_int64():
    input_cond = np.random.randn(2, 2, 3).astype(np.float16)
    inputa = np.random.randn(2, 2, 3).astype(np.float16)
    inputb = np.random.randn(2, 2, 3).astype(np.int64)
    fact = SelectFactory(input_cond, inputa, inputb)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:select算子测试，input_cond shape float16(2, 2, 3), input a shape float32(2, 2, 3), b shape float32(2, 2, 3, 3, 2)
'''


def test_select_forward_input_f16_f32_f32():
    input_cond = np.random.randn(2, 2, 3).astype(np.float16)
    inputa = np.random.randn(2, 2, 3).astype(np.float32)
    inputb = np.random.randn(2, 2, 3).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb, cond_idx=0.5)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape (2, 0, 3), cond_idx=5
'''


# 忽略 Ascend CPU GPU 环境
def test_select_forward_input_0tensor():
    input_cond = np.random.randn(2, 0, 3).astype(np.float32)
    inputa = np.random.randn(2, 0, 3).astype(np.float32)
    inputb = np.random.randn(2, 0, 3).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape (768), cond_idx=5
'''


def test_select_forward_input_768():
    input_cond = np.random.rand(768)
    inputa = np.random.randn(768).astype(np.float32)
    inputb = np.random.randn(768).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape (768, 768), cond_idx=5
'''


def test_select_forward_input_768_768():
    input_cond = np.random.rand(768, 768)
    inputa = np.random.randn(768, 768).astype(np.float32)
    inputb = np.random.randn(768, 768).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，input_cond shape float32(768, 768), cond_idx=5
'''


def test_select_abnormal_cond_input_float32_768x768():
    input_cond = np.random.randn(768, 768).astype(np.float32)
    inputa = np.array(np.random.randn(768, 768).astype(np.float32))
    inputb = np.array(np.random.randn(768, 768).astype(np.float32))
    net = Select()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_cond), Tensor(inputa), Tensor(inputb))


'''
TEST_SUMMARY:select算子测试，input array
'''


def test_select_abnormal_input_array():
    input_cond = np.array(np.random.rand(768, 768))
    inputa = np.array(np.random.randn(768, 768).astype(np.float32))
    inputb = np.array(np.random.randn(768, 768).astype(np.float32))
    net = Select()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_cond, inputa, inputb)


'''
TEST_SUMMARY:select算子测试，input list
'''


def test_select_abnormal_input_list():
    input_cond = list(np.random.rand(768, 768))
    inputa = list(np.random.randn(768, 768).astype(np.float32))
    inputb = list(np.random.randn(768, 768).astype(np.float32))
    net = Select()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_cond, inputa, inputb)


'''
TEST_SUMMARY:select算子测试，input tuple
'''


def test_select_abnormal_input_tuple():
    input_cond = tuple(np.random.rand(768, 768))
    inputa = tuple(np.random.randn(768, 768).astype(np.float32))
    inputb = tuple(np.random.randn(768, 768).astype(np.float32))
    net = Select()
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_cond, inputa, inputb)


'''
TEST_SUMMARY:select算子测试，check out_put shape
'''


def test_select_normal_input_768_768():
    input_cond = np.random.rand(768, 768)
    inputa = np.random.randn(768, 768).astype(np.float32)
    inputb = np.random.randn(768, 768).astype(np.float32)
    fact = SelectFactory(input_cond, inputa, inputb)
    out = fact.forward_mindspore_impl()
    assert out.shape == inputa.shape


'''
TEST_SUMMARY:select算子测试，input_cond shape int64(2, 2, 3), input a shape int64(2, 2, 3), 
b shape int64(2, 2, 3, 3, 2)
'''


def test_select_forward_input_int64():
    input_cond = np.random.randn(2, 2, 3).astype(np.int64)
    inputa = np.random.randn(2, 2, 3).astype(np.int64)
    inputb = np.random.randn(2, 2, 3).astype(np.int64)
    fact = SelectFactory(input_cond, inputa, inputb)
    ms_out = fact.forward_mindspore_impl()
    assert ms_out.dtype == np.int64
    std_out = fact.forward_pytorch_impl()
    allclose_nparray(std_out, ms_out, 0.001, 0.001)


'''
TEST_SUMMARY:select算子测试，shape (3, 3, 3, 3), cond_idx=5
'''


# 忽略 Ascend 环境
def test_select_forward_input_float64():
    input_cond = np.random.rand(3, 3, 3, 3)
    inputa = np.random.randn(3, 3, 3, 3).astype(np.float64)
    inputb = np.random.randn(3, 3, 3, 3).astype(np.float64)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:select算子测试，shape (3, 3, 3, 3), cond_idx=5
'''


# 忽略 Ascend CPU 环境
def test_select_forward_input_bool():
    input_cond = np.random.rand(3, 3, 3, 3)
    inputa = np.random.randn(3, 3, 3, 3).astype(np.bool_)
    inputb = np.random.randn(3, 3, 3, 3).astype(np.bool_)
    fact = SelectFactory(input_cond, inputa, inputb)
    fact.forward_cmp()
    fact.grad_cmp()

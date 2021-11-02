from ..share.ops.primitive.slice_ops import SliceFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.slice_ops import Slice
import numpy as np
import pytest

"""
TEST_SUMMARY:slice算子测试，input_shape=(n * 1024, 1270), begin=(0, 0), size=(4, 4)
"""


def test_slice_input_n1024x1270_0x0_4x4():
    for n in (128,):
        input_shape = (n * 1024, 1270)
        begin = (0, 0)
        size = (4, 4)
        fact = SliceFactory(input_shape, begin, size)
        fact.forward_cmp()
        fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 32, 6), begin=(0, 28, 0), size=(8, 4, 6)
"""


def test_slice_input_8x32x6_0x28x0_8x4x6():
    input_shape = (8, 32, 6)
    begin = (0, 28, 0)
    size = (8, 4, 6)
    fact = SliceFactory(input_shape, begin, size)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8,), begin=(0,), size=(8,),
"""


# 忽略 Ascend CPU GPU 环境
def test_slice_input_1d():
    input_shape = (8,)
    begin = (0,)
    size = (8,)
    fact = SliceFactory(input_shape, begin, size, dtype=np.uint32)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 87), begin=(0, 56), size=(8, 27)
"""


def test_slice_input_2d():
    input_shape = (8, 87)
    begin = (0, 56)
    size = (8, 27)
    fact = SliceFactory(input_shape, begin, size)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 87, 4), begin=(0, 56, 0), size=(8, 27, 4)
"""


def test_slice_input_3d():
    input_shape = (8, 87, 4)
    begin = (0, 56, 0)
    size = (8, 27, 4)
    fact = SliceFactory(input_shape, begin, size)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 87, 6), begin=(0, 79, 0), size=(8, 6, 6)，
"""


# 忽略 Ascend CPU GPU 环境
def test_slice_input_8x87x6_0x79x0_8x6x6():
    input_shape = (8, 87, 6)
    begin = (0, 79, 0)
    size = (8, 6, 6)
    fact = SliceFactory(input_shape, begin, size, dtype=np.uint16)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 87, 6), begin=(0, 57, 0), size=(8, 2, 6)
"""


# 忽略 Ascend CPU GPU 环境
def test_slice_input_8x87x6_0x57x0_8x2x6():
    input_shape = (8, 87, 6)
    begin = (0, 57, 0)
    size = (8, 2, 6)
    fact = SliceFactory(input_shape, begin, size, dtype=np.uint64)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 87, 4), begin=(0, 57, 0), size=(8, 2, 4)
"""


# 忽略 Ascend 环境
def test_slice_input_8x87x4_0x57x0_8x2x4():
    input_shape = (8, 87, 4)
    begin = (0, 57, 0)
    size = (8, 2, 4)
    fact = SliceFactory(input_shape, begin, size, dtype=np.int16)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 87, 6), begin=(0, 0, 0), size=(8, 57, 6)
"""


# 忽略 Ascend CPU GPU 环境
def test_slice_input_8x87x6_0x0x0_8x57x6():
    input_shape = (8, 87, 6)
    begin = (0, 0, 0)
    size = (8, 57, 6)
    fact = SliceFactory(input_shape, begin, size, dtype=np.uint16)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=(8, 87, 4), begin=(0, 0, 0), size=(8, 57, 4)
"""


# 忽略 CPU 环境
def test_slice_input_8x87x4_0x0x0_8x57x4():
    input_shape = (8, 87, 4)
    begin = (0, 0, 0)
    size = (8, 57, 4)
    fact = SliceFactory(input_shape, begin, size, dtype=np.uint8)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape(8,87,4), begin=bool, size=(8, 57, 4)
"""


def test_slice_begin_bool():
    input_shape = (8, 87, 4)
    begin = [True, False, True]
    size = (8, 57, 4)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape(8,87,4), begin=int, size=(8, 57, 4)
"""


def test_slice_begin_int():
    input_shape = (8, 87, 4)
    begin = 0
    size = (8, 57, 4)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape(8,87,4), begin=list, size=(8, 57, 4)
"""


def test_slice_begin_list():
    input_shape = (8, 87, 4)
    begin = [1, 0.1]
    size = (8, 57, 4)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape(8, 87, 4), size=bool, begin=(8, 57, 4)
"""


def test_slice_size_bool():
    input_shape = (8, 87, 4)
    size = True
    begin = (8, 57, 4)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape(8, 87, 4), size=list, begin=(8, 57, 4)
"""


def test_slice_size_list():
    input_shape = (8, 87, 4)
    size = [1, 0.1]
    begin = (8, 57, 4)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape(8,87,4), size=int, begin=(8, 57, 4)
"""


def test_slice_size_int():
    input_shape = (8, 87, 4)
    size = 2
    begin = (8, 57, 4)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_array, begin=(0, 0, 0), size=(8, 57, 4)
"""


def test_slice_input_array():
    input_shape = np.array([2.0, 3.1, 1.2])
    begin = (0, 0, 0)
    size = (8, 57, 4)
    net = Slice(begin, size)
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_shape)


"""
TEST_SUMMARY:slice算子测试，input_none, begin=(0, 0, 0), size=(8, 57, 4)
"""


def test_slice_input_none():
    input_shape = None
    begin = (0, 0, 0)
    size = (8, 57, 4)
    net = Slice(begin, size)
    fact = AnyNetFactory(net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_shape)


"""
TEST_SUMMARY:slice算子测试，input_shape=4d
"""


def test_slice_input_4d_dtype_float16():
    input_shape = (1, 2, 3, 4)
    begin = (0, 0, 0, 0)
    size = (1, 1, 1, 4)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=4d, float64
"""


# 忽略 Ascend 环境
def test_slice_input_4d_dtype_float64():
    input_shape = (1, 2, 3, 4)
    begin = (0, 0, 0, 0)
    size = (1, 1, 1, 4)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=5d dtype=fp32
"""


# 忽略 CPU GPU 环境
def test_slice_input_5d_dtype_float32():
    input_shape = (1, 2, 3, 4, 5)
    begin = (0, 0, 0, 0, 0)
    size = (1, 1, 1, 1, 5)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: slice算子测试， input shape [2, 32, 112, 112, 48]
              begin=[1, 2, 3, 4, 5]
              size=[1, 10, 1, 20, 40]
              type=float32
'''


# 忽略 CPU GPU 环境
def test_slice_shape_2x32x112x112x48_begin_1x2x3x4x5_size_1x10x1x20x40_fp32():
    input_shape = (2, 32, 112, 112, 48)
    begin = (1, 2, 3, 4, 5)
    size = (1, 10, 1, 20, 40)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY: slice算子测试， input shape [2, 32, 112, 112, 48]
              begin=[0, 0, 0, 0, 0]
              size=[2, 32, 112, 112, 48]
              type=float32
'''


# 忽略 CPU GPU 环境
def test_slice_shape_2x32x112x112x48_begin_0x0x0x0x0_size_2x32x112x112x48_fp32():
    input_shape = (2, 32, 112, 112, 48)
    begin = (0, 0, 0, 0, 0)
    size = (2, 32, 112, 112, 48)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=5d dtype=fp16
"""


# 忽略 CPU GPU 环境
def test_slice_input_5d_dtype_fp16():
    input_shape = (2, 32, 112, 112, 48)
    begin = (1, 2, 3, 4, 5)
    size = (1, 10, 1, 20, 40)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=5d dtype=fp64
"""


# 忽略 Ascend CPU GPU 环境
def test_slice_input_5d_dtype_fp64():
    input_shape = (2, 32, 112, 112, 48)
    begin = (1, 2, 3, 4, 5)
    size = (1, 10, 1, 20, 40)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float64)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=5d dtype=int64
"""


# 忽略 CPU GPU 环境
def test_slice_input_5d_dtype_int64():
    input_shape = (2, 32, 112, 112, 48)
    begin = (1, 2, 3, 4, 5)
    size = (1, 10, 1, 20, 40)
    fact = SliceFactory(input_shape, begin, size, dtype=np.int64)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=5d dtype=int32
"""


# 忽略 CPU GPU 环境
def test_slice_input_5d_dtype_int32():
    input_shape = (2, 32, 112, 112, 48)
    begin = (1, 2, 3, 4, 5)
    size = (1, 10, 1, 20, 40)
    fact = SliceFactory(input_shape, begin, size, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=5d dtype=int16
"""


# 忽略 Ascend CPU GPU 环境
def test_slice_input_5d_dtype_int16():
    input_shape = (2, 32, 112, 112, 48)
    begin = (1, 2, 3, 4, 5)
    size = (1, 10, 1, 20, 40)
    fact = SliceFactory(input_shape, begin, size, dtype=np.int16)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=6d
反向验证mindspore使用到pad算子，pad算子不支持int64
"""


# 忽略 CPU GPU 环境
def test_slice_input_6d_dtype_int64():
    input_shape = (1, 2, 3, 4, 5, 6)
    begin = (0, 0, 0, 0, 0, 3)
    size = (1, 1, 1, 1, 2, 2)
    fact = SliceFactory(input_shape, begin, size, dtype=np.int64)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=7d
tensorflow反向不支持7维及以上维度
"""


# 忽略 CPU GPU 环境
def test_slice_input_7d_dtype_int8():
    input_shape = (1, 2, 3, 4, 5, 6, 7)
    begin = (0, 0, 1, 2, 0, 3, 1)
    size = (1, 1, 1, 1, 2, 2, 5)
    fact = SliceFactory(input_shape, begin, size, dtype=np.int8)
    fact.forward_cmp()
    fact.output_grad_np = np.random.randn(*fact.forward_mindspore_impl().shape).astype(np.int8)
    fact.grad_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape=int32
"""


def test_slice_input_dtype_int32():
    input_shape = (56, 45)
    begin = (10, 9)
    size = (3, 6)
    fact = SliceFactory(input_shape, begin, size, dtype=np.int32)
    fact.forward_cmp()
    fact.grad_cmp()


"""
TEST_SUMMARY:slice算子测试，size greater than input
"""


def test_slice_size_greater_than_input():
    input_shape = (56, 45)
    begin = (8, 9)
    size = (1, 1, 1)
    fact = SliceFactory(input_shape, begin, size, dtype=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape=bool，Ascend环境input不支持bool类型
CPU环境错误类型不匹配，单号I25KBU
"""


# 忽略 CPU GPU 环境
def test_slice_input_dtype_bool_ascend_cpu():
    input_shape = (56, 45)
    begin = (8, 9)
    size = (3, 2)
    fact = SliceFactory(input_shape, begin, size, dtype=bool)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape=bool，GPU环境input支持bool类型
"""


# 忽略 Ascend 环境
def test_slice_input_dtype_bool_gpu():
    input_shape = (56, 45)
    begin = (8, 9)
    size = (3, 2)
    fact = SliceFactory(input_shape, begin, size, dtype=bool)
    fact.forward_cmp()


"""
TEST_SUMMARY:slice算子测试，input_shape=int32,begin is negative,GPU/CPU可以运行通过
"""


def test_slice_input_begin_negative():
    input_shape = (56, 45)
    begin = (-1, 9)
    size = (3, 6)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape=int32,size is negative
前端会加检验，size大于0，已提单I25MYZ
"""


def test_slice_input_size_negative():
    input_shape = (56, 45)
    begin = (10, 9)
    size = (-3, 6)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，input_shape less than begin add size
"""


def test_slice_input_less_than_begin_add_size():
    input_shape = (56, 45)
    begin = (10, 9)
    size = (47, 55)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，size is ()
"""


def test_slice_size_null():
    input_shape = (56, 45)
    begin = (10, 9)
    size = ()
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，size and begin is ()
"""


def test_slice_size_and_begin_null():
    input_shape = (56, 45)
    begin = ()
    size = ()
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


"""
TEST_SUMMARY:slice算子测试，size  is (0, 0),size里面的值不能为0
"""


def test_slice_size_zero_ascend():
    input_shape = (56, 45)
    begin = (10, 9)
    size = (0, 0)
    fact = SliceFactory(input_shape, begin, size)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

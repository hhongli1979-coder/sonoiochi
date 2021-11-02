import pytest
import numpy as np
from mindspore import Tensor
from mindspore import context
from ..share.ops.primitive.depthtospace_ops import DepthToSpaceFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.depthtospace_ops import DepthToSpace

'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=fp32
'''


def test_depthtospace_input_1x12x1x1():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(5,500,20,20), block_size=10, dtype=fp32
'''


def test_depthtospace_input_5x500x20x20():
    input_shape = (5, 500, 20, 20)
    dtype = np.float32
    block_size = 10
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1), block_size=2, dtype=fp32
'''


def test_depthtospace_input_1x12x1():
    input_shape = (1, 12, 1)
    dtype = np.float32
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12), block_size=2, dtype=fp32
'''


def test_depthtospace_input_1x12():
    input_shape = (1, 12, 1, 1, 1)
    dtype = np.float32
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(0,12,1,1), block_size=2, dtype=fp32
'''


def test_depthtospace_input_0x12x1x1():
    input_shape = (0, 12, 1, 1)
    dtype = np.float32
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1,1), block_size=1, dtype=fp32
'''


def test_depthtospace_input_1x12x1x1_block_size_1():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = 1
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1,1), block_size=3, dtype=fp32
'''


def test_depthtospace_input_1x12x1x1_block_size_3():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = 3
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=fp16
'''


def test_depthtospace_input_1x12x1x1_dtype_fp16():
    input_shape = (1, 12, 1, 1)
    dtype = np.float16
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=fp64
'''


def test_depthtospace_input_1x12x1x1_dtype_fp64_vm():
    input_shape = (1, 12, 1, 1)
    dtype = np.float64
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    target = context.get_context("device_target")
    if target == "CPU":
        fact.forward_cmp()
        fact.grad_cmp()
    else:
        with pytest.raises((RuntimeError, TypeError, ValueError)):
            fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=int8
'''


def test_depthtospace_input_1x12x1x1_dtype_int8():
    input_shape = (1, 12, 1, 1)
    dtype = np.int8
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=int16
'''


def test_depthtospace_input_1x12x1x1_dtype_int16():
    input_shape = (1, 12, 1, 1)
    dtype = np.int16
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=int32
'''


def test_depthtospace_input_1x12x1x1_dtype_int32():
    input_shape = (1, 12, 1, 1)
    dtype = np.int32
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=int64
'''


def test_depthtospace_input_1x12x1x1_dtype_int64():
    input_shape = (1, 12, 1, 1)
    dtype = np.int64
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=uint8
'''


def test_depthtospace_input_1x12x1x1_dtype_uint8():
    input_shape = (1, 12, 1, 1)
    dtype = np.uint8
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=uint16
'''


def test_depthtospace_input_1x12x1x1_dtype_uint16():
    input_shape = (1, 12, 1, 1)
    dtype = np.uint16
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=uint32
'''


def test_depthtospace_input_1x12x1x1_dtype_uint32():
    input_shape = (1, 12, 1, 1)
    dtype = np.uint32
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正反向测试，input_shape=(1,12,1,1), block_size=2, dtype=uint64
'''


def test_depthtospace_input_1x12x1x1_dtype_uint64():
    input_shape = (1, 12, 1, 1)
    dtype = np.uint64
    block_size = 2
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1,1), block_size=0, dtype=fp32
'''


def test_depthtospace_input_1x12x1x1_block_size_zero():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = 0
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1,1), block_size=-1, dtype=fp32
'''


def test_depthtospace_input_1x12x1x1_block_size_negative():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = -1
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1,1), block_size=2.0, dtype=fp32
'''


def test_depthtospace_input_1x12x1x1_block_size_float():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = 2.0
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1,1), block_size=(2,), dtype=fp32
'''


def test_depthtospace_input_1x12x1x1_block_size_tuple():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = (2,)
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(1,12,1,1), block_size=[2], dtype=fp32
'''


def test_depthtospace_input_1x12x1x1_block_size_list():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = [2]
    fact = DepthToSpaceFactory(input_shape, block_size, dtype=dtype)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_dtype=np, block_size=2, dtype=fp32
'''


def test_depthtospace_input_not_tensor():
    input_shape = (1, 12, 1, 1)
    dtype = np.float32
    block_size = 2
    input_np = np.random.randn(*input_shape).astype(dtype)
    net = DepthToSpace(block_size)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_np)


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=[1,12,1,1], block_size=2, dtype=fp32
'''


def test_depthtospace_input_list():
    input_a = [1, 12, 1, 1]
    block_size = 2
    net = DepthToSpace(block_size)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_a)


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input_shape=(), block_size=2, dtype=fp32
'''


def test_depthtospace_input_empty_tuple():
    input_a = ()
    block_size = 2
    net = DepthToSpace(block_size)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(input_a)


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input=tuple, block_size=2, dtype=fp32
'''


def test_depthtospace_input_tuple_tensor():
    input_a = (1, 12, 1, 1)
    block_size = 2
    net = DepthToSpace(block_size)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(input_a))


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input=list, block_size=2, dtype=fp32
'''


def test_depthtospace_input_list_tensor():
    input_a = [1, 12, 1, 1]
    block_size = 2
    net = DepthToSpace(block_size)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(input_a))


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input=bool, block_size=2, dtype=fp32
'''


def test_depthtospace_input_bool_tensor():
    input_ty = True
    block_size = 2
    net = DepthToSpace(block_size)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(input_ty))


'''
TEST_SUMMARY:DepthToSpace算子正向测试，input=int, block_size=2
'''


def test_depthtospace_input_int_tensor():
    input_pra = 8888
    block_size = 2
    net = DepthToSpace(block_size)
    fact = AnyNetFactory(net=net)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact(Tensor(input_pra))

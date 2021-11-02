import pytest
import numpy as np
from ..share.ops.primitive.batchtospacend_ops import BatchToSpaceNDFactory
from ..share.ops.primitive.batchtospacend_ops import BatchToSpaceND

'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,
block_shape=2x2,crops=0x0x0x0,dtype from float32
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x2_crops_0x0x0x0_float32():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[0, 0], [0, 0]])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x3x2x1,block_shape tuple, dtype float32
'''


def test_batchtospacend_input_4x3x2x1_blockshape_tuple():
    fact = BatchToSpaceNDFactory(input_shape=(4, 3, 2, 1),
                                 block_shape=(2, 2), crops=[[0, 0], [0, 0]])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,
block_shape=2x2,crops=0x0x0x0,dtype from float16
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x2_crops_0x0x0x0_float16():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[0, 0], [0, 0]],
                                 dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=12x1x3x2,
block_shape=4x3,crops=2x3x2x2, dtype from float32 
'''


def test_batchtospacend_input_12x1x3x2_blockshape_4x3_crops_2x3x2x2():
    fact = BatchToSpaceNDFactory(input_shape=(12, 1, 3, 2),
                                 block_shape=[4, 3], crops=[[2, 3], [2, 2]])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=12x1x3x2,
block_shape=4x3,crops=2x3x2x2, dtype from float32 
'''


def test_batchtospacend_input_12x1x3x2_blockshape_tuple_4x3_crops_2x3x2x2():
    fact = BatchToSpaceNDFactory(input_shape=(12, 1, 3, 2),
                                 block_shape=(4, 3), crops=[[2, 3], [2, 2]])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=1x1x2x2,
block_shape=2x2,crops=0x0x0x0, dtype from float32 
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x2_crops_2x0x0x2():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[2, 0], [0, 2]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=1x1x2x2,
block_shape=2,crops=0x0x0x0, dtype from float32 
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x2_crops_3x0x0x3():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[3, 0], [0, 3]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=1x1x2x2,
block_shape=2,crops=0x0x0x0, dtype from float32 
'''


def test_batchtospacend_input_2x1x1x1_blockshape_2x2_crops_0x0x0x0():
    fact = BatchToSpaceNDFactory(input_shape=(2, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=1x1x2x2,
block_shape=2,crops=0x0x0x0, dtype from float32 
'''


def test_batchtospacend_input_7x1x1x1_blockshape_3x3_crops_0x0x0x0():
    fact = BatchToSpaceNDFactory(input_shape=(7, 1, 1, 1),
                                 block_shape=[3, 3], crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,
block_shape=2x2,crops=0x0x0x0, dtype from uint32 int32 fp64
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x2_crops_0x0x0x0_typeerror():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[0, 0], [0, 0]], dtype=np.uint32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[0, 0], [0, 0]], dtype=np.int32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()

    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[0, 0], [0, 0]], dtype=np.float64)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,block_shape=2x0,crops=0x0x0x0
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x0_crops_0x0x0x0():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 0], crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=12x1x1x1,block_shape=3x2x2,crops=0x0x0x0
'''


def test_batchtospacend_input_12x1x1x1_blockshape_3x2x2_crops_0x0x0x0():
    fact = BatchToSpaceNDFactory(input_shape=(12, 1, 1, 1),
                                 block_shape=[3, 2, 2], crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x4,block_shape=2x2,crops=0x0x0x0
'''


def test_batchtospacend_input_8x8x1x1x1x1_blockshape_2x2x2_crops_0x0x0x0x0x0():
    fact = BatchToSpaceNDFactory(input_shape=(8, 8, 1, 1, 1, 1),
                                 block_shape=[2, 2, 2], crops=[[0, 0], [0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,block_shape=2x2,crops=0x0x0x0
'''


def test_batchtospacend_input_6x1x1_blockshape_3x2_crops_0x0x0x0():
    fact = BatchToSpaceNDFactory(input_shape=(6, 1, 1),
                                 block_shape=[3, 2], crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x4,block_shape=2x2,crops=0x0x0x0
'''


def test_batchtospacend_input_4x4_blockshape_2x2_crops_0x0x0x0():
    fact = BatchToSpaceNDFactory(input_shape=(4, 4),
                                 block_shape=[2, 2], crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,block_shape=2x2,crops=0x0x0x0
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x2_crops_negative_1x0x0x1():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[-1, 0], [0, -1]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,
block_shape=2x2,crops=1.0x0x0x1.0
'''


def test_batchtospacend_input_4x1x1x1_blockshape_2x2_crops_float_1x0x0x1():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2, 2], crops=[[1.0, 0], [0, 1.0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,
block_shape=2.0x2.0,crops=1x0x0x1
'''


def test_batchtospacend_input_4x1x1x1_blockshape_float_2x2_crops_1x0x0x1():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 1, 1),
                                 block_shape=[2.0, 2.0], crops=[[1, 0], [0, 1]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,block_shape=2x2,crops=1x0x0x1
'''


def test_batchtospacend_input_4x1x2x2_blockshape_tuple_2x2_crops_1x0x0x1():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 2, 2),
                                 block_shape=((2,), (2,)), crops=[[1, 0], [0, 1]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,block_shape int
'''


def test_batchtospacend_input_4x1x2x2_blockshape_int():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 2, 2),
                                 block_shape=2, crops=[[0, 0], [0, 0]])
    fact.forward_mindspore_impl()
    fact.block_shape = (2, 2)
    fact.forward_tensorflow_impl()
    fact.grad_cmp()


'''
TEST_SUMMARY:BatchToSpaceND with input_shape=4x1x1x1,crops tuple
'''


def test_batchtospacend_input_4x1x2x2_crops_tuple():
    fact = BatchToSpaceNDFactory(input_shape=(4, 1, 2, 2),
                                 block_shape=(2, 2), crops=((0, 0), (0, 0)))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:BatchToSpaceND with crops int
'''


def test_batchtospacend_crops_int():
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        BatchToSpaceND(block_shape=(2, 2), crops=0)


'''
TEST_SUMMARY:BatchToSpaceND with input_shape not tensor
'''


def test_batchtospacend_input_not_tensor():
    input_param = np.random.randn(*(4, 1, 8, 8)).astype(np.float32)
    net = BatchToSpaceND(block_shape=[2, 2], crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(input_param)

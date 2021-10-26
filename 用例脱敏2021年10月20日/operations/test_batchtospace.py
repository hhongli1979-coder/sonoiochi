import numpy as np
import pytest
from ..share.ops.primitive.batchtospace_ops import BatchToSpace
from ..share.ops.primitive.batchtospace_ops import BatchToSpaceFactory
from mindspore import context

'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=(4, 1, 2, 2), block_size=2,
crops=[[1, 2], [0, 2]] output_batch = batch/block_size/block_size;
output_h = h*block_size-crops[0][0]-crops[0][1]
'''


def test_batchtospace_input_4x1x2x2_blocksize_2_crops_6x2x0x4():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 2, 2), block_size=2, crops=[[1, 2], [0, 2]])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=(8, 7, 2, 3), block_size=2,
crops=[[1, 2], [1, 4]] output_batch = batch/block_size/block_size;
output_h = h*block_size-crops[0][0]-crops[0][1]`
'''


def test_batchtospace_input_8x7x2x3_blocksize_2_crops_6x2x1x4():
    fact = BatchToSpaceFactory(input_shape=(8, 7, 2, 3), block_size=2, crops=[[1, 2], [1, 4]])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=9x7x2x3,block_size=3,
crops=[[0, 0], [1, 4]] output_batch = batch/block_size/block_size;
output_h = h*block_size-crops[0][0]-crops[0][1]
'''


def test_batchtospace_input_9x7x2x3_blocksize_3_crops_4x2x1x4():
    fact = BatchToSpaceFactory(input_shape=(9, 7, 2, 3), block_size=3, crops=[[0, 0], [1, 4]])
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=32x1x2x2,dtype=float16
output_batch = batch/block_size/block_size; output_h = h*block_size-crops[0][0]-crops[0][1]
'''


def test_batchtospace_input_32x1x2x2_blocksize_2_crops_6x2x0x4_float16():
    fact = BatchToSpaceFactory(input_shape=(32, 1, 7, 9), block_size=2, crops=[[6, 2], [0, 4]],
                               dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=1x1x2x2,dtype=int32,目前GE后端不支持
'''


def test_batchtospace_input_4x1x2x2_blocksize_2_crops_6x2x0x4_int32():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 9, 7), block_size=2, crops=[[6, 2], [0, 4]],
                               dtype=np.int32)
    target = context.get_context('device_target')
    if target == 'GPU':
        fact.forward_cmp()
        fact.grad_cmp()
    else:
        with pytest.raises((RuntimeError, TypeError, ValueError)):
            fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=3D,input要求4D
'''


def test_batchtospace_input_4x2x2_block_size_2():
    fact = BatchToSpaceFactory(input_shape=(4, 2, 2), block_size=2, crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "The 'rank of input_x' should be = : 4, but got 3." in str(err.value)


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=2D,input要求4D
'''


def test_batchtospace_input_4x2_block_size_2():
    fact = BatchToSpaceFactory(input_shape=(4, 2), block_size=2, crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape=1x1x2x2,block_size=1, 要求block_size>1
'''


def test_batchtospace_input_4x1x2x2_blocksize_1():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 2, 2), block_size=1, crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with input_shape can be divsiable by block_size
'''


def test_batchtospace_input_10x1x2x3_block_size_2_crops_0():
    fact = BatchToSpaceFactory(input_shape=(10, 1, 2, 3), block_size=2, crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "must be divided" in str(err.value)


'''
TEST_SUMMARY:test operator BatchToSpace ;output_h = h*block_size-crops[0][0]-crops[0][1] = 0
'''


def test_batchtospace_input_8x1x2x2_block_size_2_crops_4x0x0x4():
    fact = BatchToSpaceFactory(input_shape=(8, 1, 2, 2), block_size=2, crops=[[4, 0], [0, 4]])
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "For 'BatchToSpace', the 'x block shape prod' should be > crops sum: 4, " \
           "but got 4." in str(err.value)


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2.0,要求block_size int type
'''


def test_batchtospace_input_4x1x2x2_block_size_float_crops_0():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 2, 2), block_size=2.0, crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "should be int" in str(err.value)


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2.0,要求block_size int type
'''


def test_batchtospace_input_4x1x2x2_block_size_tuple():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 2, 2), block_size=(2, 2), crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)) as err:
        fact.forward_mindspore_impl()
    assert "should be int" in str(err.value)


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2,crops=-1(should be >=0)
'''


def test_batchtospace_input_4x1x8x8_block_size_2_crops_neg1():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 8, 8), block_size=2, crops=[[-1, -1], [-1, -1]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2,crops=[[0],[0]]
'''


def test_batchtospace_input_1x1x8x8_block_size_2_crops_2x1():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 8, 8), block_size=2, crops=[[0], [0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2,crops=[[0,0]]
'''


def test_batchtospace_input_1x1x8x8_block_size_2_crops_1x2():
    fact = BatchToSpaceFactory(input_shape=(1, 1, 8, 8), block_size=2, crops=[[0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2,crops=[[0,0],[0,0],[0,0]]
'''


def test_batchtospace_input_1x1x8x8_block_size_2_crops_3x2():
    fact = BatchToSpaceFactory(input_shape=(1, 1, 8, 8), block_size=2,
                               crops=[[0, 0], [0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with pad=float
'''


def test_batchtospace_input_1x1x2x2_blocksize_2_crops_6x2xfloatx4():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 2, 2), block_size=2, crops=[[6, 2], [2.0, 4]],
                               dtype=np.float32)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2,crops tuple
'''


def test_batchtospace_input_4x1x2x2_block_size_2_crops_tuple():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 2, 2), block_size=2, crops=((0, 0), (0, 0)))
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator BatchToSpace with block_size = 2,crops int
'''


def test_batchtospace_input_4x1x2x2_block_size_2_crops_int():
    fact = BatchToSpaceFactory(input_shape=(4, 1, 2, 2), block_size=2, crops=0)
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator BatchToSpace input not tensor
'''


def test_batchtospace_input_not_tensor():
    input1 = np.random.randn(*(4, 1, 8, 8)).astype(np.float32)
    net = BatchToSpace(block_size=2, crops=[[0, 0], [0, 0]])
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        net(input1)

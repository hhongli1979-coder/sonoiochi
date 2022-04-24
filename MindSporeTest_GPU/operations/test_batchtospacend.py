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



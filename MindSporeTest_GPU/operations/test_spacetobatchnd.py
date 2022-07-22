import pytest
import numpy as np
from ..share.ops.primitive.spacetobatchnd_ops import SpaceToBatchND
from ..share.ops.primitive.spacetobatchnd_ops import SpaceToBatchNDFactory

'''
TEST_SUMMARY:test operator SpaceToBatchND with input_shape=1x1x2x2,block_shape=2x2
'''


def test_spacetobatchnd_input_1x1x2x2_blockshape_2x2_padding_0():
    fact = SpaceToBatchNDFactory(input_shape=(1, 1, 2, 2),
                                 block_shape=(1, 1), padding=[[0, 0], [0, 0]])
    fact.forward_cmp()
    fact.grad_cmp()



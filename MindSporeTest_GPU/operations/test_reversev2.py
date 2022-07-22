import numpy as np
from mindspore import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.reversev2d_ops import ReverseV2Factory
from ..share.ops.primitive.reversev2d_ops import ReverseV2
import pytest

'''
TEST_SUMMARY:test operator Reversev2, given (input_x=(6,32),axis=[0,1],dtype=np.float32)
'''


def test_reversev2_input_6x32():
    fact = ReverseV2Factory(input_x=(6, 32), axis=[1], dtype=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()



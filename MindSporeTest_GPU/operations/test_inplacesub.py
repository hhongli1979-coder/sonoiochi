import pytest
import numpy as np
from mindspore import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.inplacesub_ops import InplaceSubFactory
from ..share.ops.primitive.inplacesub_ops import InplaceSub

'''
TEST_SUMMARY:test operator InplaceSub, given (input_shape=(8, 64),
target_shape=(1, 64),dtype=np.float32)
'''


def test_inplacesub_input_8_64_float32():
    fact = InplaceSubFactory(input_shape=(8, 64), indices=(0, 7),
                             target_shape=(2, 64), dtype=np.float32)
    fact.forward_cmp()



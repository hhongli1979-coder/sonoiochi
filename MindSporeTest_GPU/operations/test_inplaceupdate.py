import numpy as np
from mindspore import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.inplaceupdate_ops import InplaceUpdateFactory
from ..share.ops.primitive.inplaceupdate_ops import InplaceUpdate
import pytest

'''
TEST_SUMMARY:test operator InplaceSub, given (input_shape=(32,),target_shape=(4,),dtype=np.float16)
'''


def test_inplaceupdate_input_32_float16():
    fact = InplaceUpdateFactory(input_shape=(32,), target_shape=(4,), indices=(0, 1, 5, 6),
                                dtype=np.float16)
    fact.forward_cmp()



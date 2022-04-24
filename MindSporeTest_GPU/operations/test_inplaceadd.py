import pytest
import numpy as np
from mindspore import Tensor
from ..share import AnyNetFactory
from ..share.ops.primitive.inplaceadd_ops import InplaceAddFactory
from ..share.ops.primitive.inplaceadd_ops import InplaceAdd


'''
TEST_SUMMARY:test operator InplaceAdd, given (inputx_shape=(8, 64),
inputv_shape=(1, 64),dtype=np.float32)
'''


def test_inplaceadd_input_2d_1():
    fact = InplaceAddFactory(inputx_shape=(32, 16), inputv_shape=(1, 16), indices=(2,),
                             dtype1=np.float32, dtype2=np.float32)
    fact.forward_cmp()



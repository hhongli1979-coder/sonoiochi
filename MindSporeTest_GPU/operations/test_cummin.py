import numpy as np
import pytest
from mindspore import Tensor
from mindspore import Parameter
from mindspore.common import dtype as mstype
from ..share import AnyNetFactory
from ..share.ops.primitive import CumminMock
from ..share.ops.primitive.cummin_ops import Cummin
import mindspore.context as context

'''
TEST_SUMMARY: test cummin base function
input_x must be a type of {Tensor[Int8], Tensor[Int32], Tensor[UInt8],
Tensor[Float16], Tensor[Float32]
'''


def test_cummin_shape_6x3x7():
    input_x = Tensor(np.random.randn(6, 3, 7), dtype=mstype.float32)
    fact = CumminMock(attributes={'axis': 0}, inputs=[input_x])
    fact.forward_cmp()



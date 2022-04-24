from ..share.ops.primitive import SeLUMock
from ..share.ops.primitive.selu_ops import SeLU
from mindspore import Tensor
import numpy as np
import pytest
from ..share.meta import AnyNetFactory
from mindspore.common import dtype as mstype

'''
TEST_SUMMARY:test selu, input shape= (10, 8),fp32
'''


def test_selu_2d_fp32():
    x = Tensor(np.random.random((10, 8)).astype(np.float32), dtype=mstype.float32)
    fact = SeLUMock(inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()



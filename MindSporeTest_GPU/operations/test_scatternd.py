import numpy as np
import pytest
from mindspore.common.tensor import Tensor
from mindspore.ops import operations as op

from ..share.ops.primitive.scatternd_ops import ScatterNdFactory
from ..share import AnyNetFactory

'''
TEST_SUMMARY:scatternd算子正向测试，input_shape:(256, 1), (256,), (245520,)
'''


def test_scatternd_input_256x1_256_245520():
    fact = ScatterNdFactory((256, 1), (256,), (245520,))
    fact.forward_cmp()
    fact.grad_cmp()



from ..share.ops.primitive.accumulatenv2_ops import AccumulateNV2Factory
from ..share import AnyNetFactory
from ..share.ops.primitive.accumulatenv2_ops import AccumulateNV2
from mindspore import Tensor
import numpy as np
import pytest

'''
TEST_SUMMARY:test operator accumulatenv2 with input 32x64 and dtype floa16
'''


def test_accumulatenv2_input_32x64_n_2():
    fact = AccumulateNV2Factory(input_shape=(32, 64), n=2, dtype=np.float16)
    fact.forward_cmp()
    fact.grad_cmp()



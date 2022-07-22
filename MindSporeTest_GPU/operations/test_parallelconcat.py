from ..share import AnyNetFactory
import numpy as np
from ..share.ops.primitive.parrelconcat_ops import ParallelConcatFactory
from ..share.ops.primitive.parrelconcat_ops import ParallelConcat
from mindspore import Tensor
import pytest

'''
TEST_SUMMARY:parrelconcat算子正向测试,
'''


def test_parrelconcat_input_3tensor_2d():
    fact = ParallelConcatFactory(True, input_shape=(1, 2), n=3, dtype=np.float32)
    fact.forward_cmp()



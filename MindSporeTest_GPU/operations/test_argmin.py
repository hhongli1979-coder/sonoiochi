from ..share.ops.primitive.argmin_ops import ArgminFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.argmin_ops import Argmin
from ..share.utils import allclose_nparray
from mindspore.common.tensor import Tensor
import mindspore.ops.operations as op
import numpy as np
import pytest

'''
TEST_SUMMARY:argmin算子正向测试，input_shape=(512, ), axis=-1, output_type=ms.int64, dtype=fp32
'''


def test_argmin_forward_input_512():
    input_shape = (512,)
    axis = -1
    output_type_np = np.int64
    fact = ArgminFactory(input_shape, axis, output_type_np)
    fact.forward_cmp()



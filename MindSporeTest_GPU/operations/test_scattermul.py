from ..share.ops.primitive.scattermul_ops import ScatterMulFactory
import numpy as np
from mindspore import Tensor
from ..share.utils import allclose_nparray
import mindspore.ops.operations as op
import pytest

'''
TEST_SUMMARY:ScatterMul算子正向测试，input_2x3x4_indice_2x3_update_2x3x3x4
'''


def test_scattermul_input_2x3x4_indice_2x3_update_2x3x3x4():
    fact = ScatterMulFactory(input_shape=(2, 3, 4), indices_shape=(2, 3), update_shape=(2, 3, 3, 4),
                             index_max=2)
    fact.forward_cmp()



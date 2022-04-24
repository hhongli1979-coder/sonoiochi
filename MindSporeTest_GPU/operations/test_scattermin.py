import numpy as np
from ..share.ops.primitive.scattermin_ops import ScatterMinFactory
from ..share.ops.primitive.scattermin_ops import ScatterMin
from mindspore.common.parameter import Parameter
from mindspore import Tensor
import mindspore
import pytest

'''
TEST_SUMMARY:scattermin算子正向用例：input_x=3d,indices=5d
'''


def test_scattermin_input_3d_indice_5d():
    fact = ScatterMinFactory(input_shape=(4, 3, 4), indices_shape=(6, 5, 3, 4, 8),
                             update_shape=(6, 5, 3, 4, 8, 3, 4), index_max=4)
    fact.forward_cmp()



import numpy as np
from ..share.ops.primitive.scattermax_ops import ScatterMaxFactory
from ..share.utils import allclose_nparray
import pytest

'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=3D, indices_shape=2D
'''


def test_scattermax_input_2x3x4x5_indice_2x3_update_2x3x3x4():
    fact = ScatterMaxFactory(input_shape=(2, 3, 4), indices_shape=(2, 3), update_shape=(2, 3, 3, 4),
                             index_max=2, use_locking=False, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()



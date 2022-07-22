import numpy as np
from ..share.ops.primitive.scatterdiv_ops import ScatterDivFactory
from ..share import AnyNetFactory
from mindspore.ops import ScatterDiv
from mindspore import Tensor
from mindspore import Parameter
import pytest

'''
TEST_SUMMARY:update_shape=indices_shape+input_shape[1:],and the values of indices < shape_index
             input_shape=1D, indices_shape=1D
'''


def test_scatterdiv_input_2_indice_8_update_8x2():
    fact = ScatterDivFactory(input_shape=(2,), indices_shape=(8,), update_shape=(8,), index_max=1,
                             use_locking=True, dtype1=np.float32, dtype2=np.int32,
                             dtype3=np.float32)
    fact.forward_cmp()



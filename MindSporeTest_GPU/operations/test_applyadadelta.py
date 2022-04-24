from ..share.ops.primitive.applyadadelta_ops import ApplyAdadeltaFactory
from ..share.ops.primitive.applyadadelta_ops import ApplyAdadelta
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import Tensor
import numpy as np
import mindspore as ms
import pytest

'''
TEST_SUMMARY: test operator ApplyAdadelta, input_shape=(3, 3)
'''


def test_applyadadelta_input_shape_3x3():
    fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(3, 3), accum_update_shape=(3, 3),
                                lr=0.001, rho=0.1, epsilon=0.1, grad=(3, 3), dtype=np.float32)
    fact.forward_cmp()



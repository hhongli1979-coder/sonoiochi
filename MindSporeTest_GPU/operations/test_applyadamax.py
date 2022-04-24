from ..share.ops.primitive.applyadamax_ops import ApplyAdaMaxFactory
from ..share.ops.primitive.applyadamax_ops import ApplyAdaMax
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import Tensor
import numpy as np
import mindspore as ms
import pytest

'''
TEST_SUMMARY: test operator ApplyAdaMax, input_shape=(3, 3)
'''


def test_applyadamax_input_shape_3x3():
    fact = ApplyAdaMaxFactory(var_shape=(3, 3), m_shape=(3, 3), v_shape=(3, 3), beta1_power=0.1,
                              lr=0.001, beta1=0.1, beta2=0.1, epsilon=0.1, grad=(3, 3),
                              dtype=np.float32)
    fact.forward_cmp()



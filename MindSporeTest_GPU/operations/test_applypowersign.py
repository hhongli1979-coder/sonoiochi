from ..share.ops.primitive.applypowersign_ops import ApplyPowerSignFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.applypowersign_ops import ApplyPowerSign
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import Tensor
import numpy as np
import mindspore as ms
import pytest

'''
TEST_SUMMARY: test operator ApplyPowerSign, input_shape=(8, )
'''


def test_applypowersign_input_shape_8():
    fact = ApplyPowerSignFactory(var_shape=(8,), m_shape=(8,), lr=0.0001, logbase=0.1,
                                 sign_decay=0.99, beta=0.9,
                                 grad=(8,), dtype=np.float32)
    fact.forward_cmp()



import numpy as np
import pytest
from mindspore import context
from mindspore import Tensor
from mindspore import Parameter
from mindspore.common import dtype as mstype
from ..share.ops.primitive.applykerasmomentum_ops import ApplyKerasMomentumNet
from ..share.ops.primitive import ApplyKerasMomentumMock

'''
TEST_SUMMARY: test ApplyKerasMomentum with
            'var' shape 32X32, dtype fp32,
            'accum' shape 32X32, dtype fp32,
            'lr' shape 0, dtype fp32,
            'grad' shape 32X32, dtype fp32,
            'momentum' shape 0, dtype fp32,
            'use_locking': default False,
            'use_nesterov': default False
'''


def test_applykerasmomentum_use_locking_false_use_nesterov_false():
    var = Parameter(Tensor(np.random.randn(32, 32)).astype(np.float32), name="var")
    accum = Parameter(Tensor(np.random.randn(32, 32)).astype(np.float32), name="accum")
    lr = Tensor(np.random.randn(), dtype=mstype.float32)
    grad = Tensor(np.random.randn(32, 32), dtype=mstype.float32)
    momentum = Tensor(np.random.randn(), dtype=mstype.float32)
    fact = ApplyKerasMomentumMock(attributes={'use_locking': False, 'use_nesterov': False},
                                  inputs=[var, accum, lr, grad, momentum])
    fact.forward_cmp()



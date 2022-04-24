from mindspore import Tensor
from mindspore import Parameter
from mindspore.common import dtype as mstype
from ..share.ops.primitive.applyadagradda_ops import ApplyAdagradDANet
from ..share.ops.primitive import ApplyAdagradDAMock
import numpy as np
import pytest

'''
TEST_SUMMARY: test ApplyAdagradDA with 'var' shape 128x128, dtype fp32,
              'gradient_accumulator' shape 64x64, dtype fp32,
              'gradient_squared_accumulator' shape 128x128, dtype fp32,
              'lr' shape 0, dtype fp16, 'l1' shape 0, dtype fp32,
              'l2' shape 0, dtype fp16, 'global_step' shape 0, dtype fp32,
              'use_locking': default False
'''


def test_applyadagradda_use_locking_false():
    var = Parameter(Tensor(np.random.rand(128, 128).astype(np.float32)), name="var")
    gradient_accumulator = Parameter(Tensor(np.random.rand(128, 128).astype(np.float32)),
                                     name="gradient_accumulator")
    gradient_squared_accumulator = Parameter(Tensor(np.random.rand(128, 128).astype(np.float32)),
                                             name="gradient_squared_accumulator")
    grad = Tensor(np.random.randn(128, 128).astype(np.float32))
    lr = Tensor(0.001, mstype.float16)
    l1 = Tensor(0.001, mstype.float32)
    l2 = Tensor(0.001, mstype.float16)
    global_step = Tensor(2, mstype.int32)
    fact = ApplyAdagradDAMock(
        inputs=[var, gradient_accumulator, gradient_squared_accumulator, grad, lr, l1, l2,
                global_step])
    fact.forward_cmp()



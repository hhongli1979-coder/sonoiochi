from ..share import AnyNetFactory
from ..share.ops.primitive import MulNoNanMock
from ..share.ops.primitive.mulnonan_ops import MulNoNan
from ..share.utils import allclose_nparray
from ..share.grad import GradOfAllInputs
import numpy as np
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.common import dtype_to_nptype
from mindspore.common.parameter import Parameter
import pytest
import tensorflow as tf

'''
TEST_SUMMARY:MulNoNan算子正反向测试，input_x shape=(6,), dtype=float32, input_y shape=(6,),
dtype=float32
'''


def test_mulnonan_inputx_inputy_1d_fp32():
    input_list = []
    input_list.append(Tensor(np.random.randn(6, ).astype(np.float32), dtype=mstype.float32))
    input_list.append(Tensor(np.random.randn(6, ).astype(np.float32), dtype=mstype.float32))
    fact = MulNoNanMock(inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()



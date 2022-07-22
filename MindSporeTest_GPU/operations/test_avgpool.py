from ..share.ops.primitive import AvgPoolMock
from ..share.ops.primitive.avgpool_ops import AvgPool
import numpy as np
from mindspore import Tensor
from mindspore.common import dtype as mstype
import pytest


'''
TEST_SUMMARY:AvgPool算子正反向测试,input_shape=(2,256,24,40),dtype=float16,
'kernel_size': 5,'stride': 2,'pad_mode':'valid'
'''


def test_avgpool_input_2x256x24x40_ksize_5_stride_2_padmode_valid():
    input_list = []
    input_list.append(
        Tensor(np.random.randn(2, 256, 24, 40).astype(np.float16), dtype=mstype.float16))
    attributes = {'kernel_size': 5, 'stride': 2, 'pad_mode': 'valid'}
    fact = AvgPoolMock(attributes=attributes, inputs=input_list)
    fact.forward_cmp()
    fact.grad_cmp()



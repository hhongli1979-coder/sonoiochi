from ..share.ops.primitive import AvgPool3DMock
from ..share.ops.primitive.avgpool3d_ops import AvgPool3D
from mindspore import Tensor
import numpy as np
import pytest
from ..share.meta import AnyNetFactory

'''
TEST_SUMMARY:avgpool3d 算子测试, input 5d,ksize 1, strides 1, pad_mode is valid,
divisor_override is 2, fp16
'''


def test_avgpool3d_2x3x7x8x9_ksize_1_strides_1_pad_mode_valid_divisor_override_2_valid_fp16():
    x = Tensor(np.random.randn(2, 3, 7, 8, 9).astype(np.float16))
    fact = AvgPool3DMock(attributes={'kernel_size': 1, "strides": 1, "pad_mode": "valid", "pad": 0,
                                     "ceil_mode": False, "count_include_pad": True,
                                     "divisor_override": 2, "data_format": "NCDHW"},
                         inputs=[x])
    fact.forward_cmp()
    fact.grad_cmp()



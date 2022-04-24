from ..share.ops.primitive import Conv3DTransposeFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.conv3dtranspose_ops import Conv3DTransposeNet
from ..share.utils import allclose_nparray
from mindspore import Tensor
import numpy as np
import pytest
import torch
import mindspore.common.dtype as mstype

'''
TEST_SUMMARY:test operator conv3dtranspose with input shape 1x64x16x50
'''


def test_conv3dtranspose_input_32x16x10x32x32():
    fact = Conv3DTransposeFactory(dout_shape=(32, 16, 10, 32, 32), in_channel=16, out_channel=3,
                                  kernel_size=(4, 6, 2), dtype=np.float32, weight_dtype=np.float32)
    fact.forward_cmp()
    fact.loss = 0.0002
    fact.grad_cmp()



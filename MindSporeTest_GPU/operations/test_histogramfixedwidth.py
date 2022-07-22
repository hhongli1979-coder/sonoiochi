import pytest
import numpy as np
from mindspore import Tensor
from ..share.utils import allclose_nparray
from ..share import AnyNetFactory
from ..share.ops.primitive.histogramfixedwidth_ops import HistogramFixedWidthFactory
from ..share.ops.primitive.histogramfixedwidth_ops import HistogramFixedWidth
import mindspore as ms

'''
TEST_SUMMARY:test operator histogramfixedwidth, given (input_x=(32,), input_v=(-50, 200),
nbins=12,dtype1=np.float32)
'''


def test_histogramfixedwidth_input_32_float32():
    fact = HistogramFixedWidthFactory(input_x=(32,), input_v=(-50, 200), nbins=12, dtype="int32",
                                      dtype1=np.float32)
    fact.forward_cmp()



from ..share.ops.primitive.unsortedsegmentmax_ops import UnsortedSegmentMaxFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.unsortedsegmentmax_ops import UnsortedSegmentMax
from mindspore import Tensor
import numpy as np
import pytest

"""
TEST_SUMMARY:
Test operator unsortedsegmentmax,input_shape=(3,3),segment_ids=(2,0,1), num_segments=3
"""


def test_unsortedsegmentmax_input_3x3_segments_2x0x1_numseg_3():
    fact = UnsortedSegmentMaxFactory(input_shape=(3, 3), segment_ids=(2, 0, 1), num_segments=3)
    fact.forward_cmp()
    fact.grad_cmp()

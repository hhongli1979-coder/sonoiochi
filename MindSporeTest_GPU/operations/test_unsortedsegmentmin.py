import pytest
from mindspore import Tensor
import numpy as np
from ..share.ops.primitive.unsortedsegmentmin_ops import UnsortedSegmentMinFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.unsortedsegmentmin_ops import UnsortedSegmentMin

'''
TEST_SUMMARY:
Test operator unsortedsegmentmin,input_shape=(3,4),segment_ids=(2,0,1), num_segments=3
'''


def test_unsortedsegmentmin_input_3x4_segments_0x1x2_numseg_3():
    fact = UnsortedSegmentMinFactory(input_shape=(3, 4),
                                     segment_ids=(2, 0, 1), num_segments=3)
    fact.forward_cmp()
    fact.grad_cmp()



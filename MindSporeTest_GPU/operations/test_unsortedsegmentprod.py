from ..share.ops.primitive.unsortedsegmentprod_ops import UnsortedSegmentProdFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.unsortedsegmentprod_ops import UnsortedSegmentProd
from mindspore import Tensor
import numpy as np
import pytest

'''
TEST_SUMMARY:
unsortedsegmentprod,input_shape=(3,),segment_ids=(2,0,1), num_segments=3
'''


def test_unsortedsegmentprod_input_3_segments_2x0x1_numseg_3():
    fact = UnsortedSegmentProdFactory(input_shape=(3,), segment_ids=(2, 0, 1),
                                      num_segments=3, dtype1=np.float32)
    fact.forward_cmp()
    fact.grad_cmp()



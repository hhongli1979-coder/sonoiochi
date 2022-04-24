from ..share.ops.primitive.ctcgreedydecoder_ops import CTCGreedyDecoderFactory
from ..share import AnyNetFactory
from ..share.ops.primitive.ctcgreedydecoder_ops import CTCGreedyDecoder
from mindspore import Tensor
import mindspore.ops as op
import numpy as np
import pytest

'''
TEST_SUMMARY:test operator ctcgreedydecoder with input 32x64 and dtype floa32
'''


def test_ctcgreedydecoder_input_1x1x1_merge_true():
    fact = CTCGreedyDecoderFactory(input_shape=(4, 8, 16), sequence_shape=(8,), merge_repeated=True,
                                   dtype1=np.float32, dtype2=np.int32)
    fact.forward_cmp()



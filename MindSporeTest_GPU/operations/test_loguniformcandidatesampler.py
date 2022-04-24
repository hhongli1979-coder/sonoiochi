from ..share import AnyNetFactory
from ..share.ops.primitive.loguniformcandidatesampler_ops import LogUniformCandidateSamplerFactory
from ..share.ops.primitive.loguniformcandidatesampler_ops import LogUniformCandidateSampler
from mindspore import Tensor
import numpy as np
import pytest
from ..share.utils import allclose_nparray

"""
TEST_SUMMARY:
Test operator LogUniformCandidateSampler with params is default
"""


def test_loguniformcandidatesampler_params_default():
    fact = LogUniformCandidateSamplerFactory(5, np.int64, 1, 5, True, 5)
    fact.forward_cmp()


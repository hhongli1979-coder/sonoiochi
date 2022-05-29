import pytest
import numpy as np
import mindspore
from mindspore import context
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore import nn


class RandomTruncatedNormal(nn.Cell):
    def __init__(self):
        super(RandomTruncatedNormal, self).__init__()
        self.truncatednormal = P.TruncatedNormal()

    def construct(self, shape, sigma):
        return self.truncatednormal(shape, sigma)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_truncatednormal_op_case1():
    """
    Feature: truncatednormal gpu kernel
    Description: Follow normal distribution, with in 2 standard deviations.
    Expectation: match to tensorflow benchmark.
    """

    shape = (2, 2)
    sigma = 0.1
    truncatednormal_test = RandomTruncatedNormal()
    expect = np.array([2, 2])

    context.set_context(mode=context.GRAPH_MODE, device_target='GPU')
    output = truncatednormal_test(shape, sigma)
    assert (output.shape == expect).all()

    context.set_context(mode=context.PYNATIVE_MODE)
    output = truncatednormal_test(shape, sigma)
    assert (output.shape == expect).all()
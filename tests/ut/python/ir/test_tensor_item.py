from mindspore import Tensor
import numpy as np


def test_tensor_item():
    """
    Feature: tensor.item()
    Description: validate the output of tensor.item(), should be the same as tensor.item(0)
    Expectation: success
    """
    x = Tensor([0])
    a = x.item()
    y = Tensor([0])
    b = y.item(0)
    assert np.array_equal(a, b)





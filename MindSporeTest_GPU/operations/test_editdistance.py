from ..share.ops.primitive import EditDistanceMock
import numpy as np
from mindspore import Tensor
import pytest
import mindspore

'''
TEST_SUMMARY:EditDistance operation test:h_indices is (3,3),t_indices is (4,3), normalize = True
'''


def test_editdistance_input_defualt():
    h_indices = Tensor(np.array([[0, 0, 0], [1, 0, 1], [1, 1, 1]]).astype(np.int64))
    h_values = Tensor(np.array([1, 2, 3]).astype(np.float32))
    h_shape = Tensor(np.array([1, 1, 2]).astype(np.int64))
    t_indices = Tensor(np.array([[0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]]).astype(np.int64))
    t_value = Tensor(np.array([1, 3, 2, 1]).astype(np.float32))
    t_shape = Tensor(np.array([2, 2, 2]).astype(np.int64))
    normalize = True
    fact = EditDistanceMock(attributes={'normalize': normalize},
                            inputs=[h_indices, h_values, h_shape, t_indices, t_value, t_shape])
    fact.forward_cmp()



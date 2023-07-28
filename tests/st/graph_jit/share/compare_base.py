import copy
import numpy as np
from mindspore.train.serialization import load_checkpoint
from mindspore.train.serialization import load_param_into_net
from .utils import _count_unequal_element


class CompareBase(object):
    def __init__(self):
        pass

    # compare the data which is numpy array type
    def compare_nparray(self, data_expected, data_me, rtol, atol, equal_nan=True):
        if np.any(np.isnan(data_expected)):
            assert np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan)
        elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
            _count_unequal_element(data_expected, data_me, rtol, atol)
        else:
            assert np.array(data_expected).shape == np.array(data_me).shape

comparebase = CompareBase()
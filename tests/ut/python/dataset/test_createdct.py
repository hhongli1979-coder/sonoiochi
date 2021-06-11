from mindspore import log as logger
from mindspore import Tensor
import mindspore._c_dataengine as cde
import mindspore.dataset as ds
import mindspore.dataset.audio.transforms as audio
import mindspore.ops.operations as op
import numpy as np
import os
import pandas as pd
import pytest
import string
import time


def test_acc_createdct_mindspore_001():
    """ mindspore eager mode acc testcase:createdct op"""
    output = audio.CreateDct(200, 400, "None")
    return output


def test_acc_createdct_mindspore_003():
    """ mindspore eager mode acc testcase:createdct op"""
    output = audio.CreateDct(200, 400, "ortho")
    print(output)
    return output


def test_invalid_input():
    def test_invalid_input(test_name, n_mfcc, n_mels, norm, error, error_msg):
        logger.info("Test CreateDct with bad input: {0}".format(test_name))
        with pytest.raises(error) as error_info:
            audio.CreateDct(n_mfcc, n_mels, norm)
        assert error_msg in str(error_info.value)

    test_invalid_input("invalid n_mfcc parameter type as a float", 100.5, 200, "None", TypeError,
                       "n_mfcc should be a single integer.")
    test_invalid_input("invalid n_mfcc parameter type as a String", "100", 200, "None", TypeError,
                       "n_mfcc should be a single integer.")
    test_invalid_input("invalid n_mels parameter type as a String", 100, "200", "None", TypeError,
                       "n_mels should be a single integer.")
    test_invalid_input("invalid n_mfcc parameter value", None, 100, "None", TypeError,
                       "n_mfcc should be a single integer.")
    test_invalid_input("invalid n_mels parameter value", 100, None, "None", TypeError,
                       "n_mels should be a single integer.")

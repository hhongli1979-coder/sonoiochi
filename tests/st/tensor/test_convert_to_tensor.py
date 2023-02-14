# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Test convert to Tensor"""
import pytest
import numpy as np

import mindspore.nn as nn
from mindspore import Tensor


def test_convert_to_tensor_expand_dims():
    """
    Feature: Check the type of input_data for Tensor.
    Description: Convert to Tensor by np.expend_dims.
    Expectation: Throw TypeError.
    """
    a = Tensor(np.array([1, 2, 3]).astype(np.float32))
    out = np.expand_dims(a, -1)
    with pytest.raises(TypeError) as ex:
        Tensor(out)
    assert "initializing tensor by numpy array failed" in str(ex.value)


def test_convert_to_tensor_range1():
    """
    Feature: Check the type of input_data for Tensor.
    Description: Convert to Tensor by nn.Range.
    Expectation: Throw TypeError.
    """
    with pytest.raises(TypeError) as ex:
        nn.Range(Tensor(int(1)), 20, 1)
    assert "initializing tensor by numpy array failed" in str(ex.value)


def test_convert_to_tensor_range2():
    """
    Feature: Check the type of input_data for Tensor.
    Description: Convert to Tensor by nn.Range.
    Expectation: Throw TypeError.
    """
    with pytest.raises(TypeError) as ex:
        nn.Range(1, Tensor(int(20)), 1)
    assert "initializing tensor by numpy array failed" in str(ex.value)


def test_convert_to_tensor_range3():
    """
    Feature: Check the type of input_data for Tensor.
    Description: Convert to Tensor by nn.Range.
    Expectation: Throw TypeError.
    """
    with pytest.raises(TypeError) as ex:
        nn.Range(1, 20, Tensor(int(1)))
    assert "initializing tensor by numpy array failed" in str(ex.value)

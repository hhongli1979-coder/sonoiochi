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
"""
Test lite Tensor method set_data_ref_numpy.
"""

import pytest
import numpy as np

import mindspore_lite as mslite


def test_set_data_ref_numpy_by_valid_array():
    """
    test set_data_ref_numpy by 'C' order ndarray.
    """
    tensor = mslite.Tensor()
    tensor.shape = [2, 2]
    tensor.dtype = mslite.DataType.FLOAT32
    in_data = np.array([[2, 3], [4, 5]], dtype=np.float32, order='C')
    tensor.set_data_ref_numpy(in_data)
    in_data[0] = 88
    assert np.array_equal(in_data, tensor.get_data_to_numpy())


def test_set_data_ref_numpy_by_invalid_array():
    """
    test set_data_ref_numpy by 'F' order ndarray.
    """
    tensor = mslite.Tensor()
    tensor.shape = [1, 3, 2, 2]
    tensor.dtype = mslite.DataType.FLOAT32
    in_data = np.array([[2, 3], [4, 5]], dtype=np.float32, order='F')
    with pytest.raises(TypeError):
        tensor.set_data_ref_numpy(in_data)


def test_set_data_ref_numpy_by_list():
    """
    test set_data_ref_numpy by list.
    """
    tensor = mslite.Tensor()
    in_data = (0.1, 0.2, 0.3)
    with pytest.raises(TypeError):
        tensor.set_data_ref_numpy(in_data)


def test_set_data_ref_numpy_by_wrong_dtype_array():
    """
    test set_data_ref_numpy by wrong data type ndarray.
    """
    tensor = mslite.Tensor()
    tensor.shape = [2, 2]
    tensor.dtype = mslite.DataType.FLOAT32
    in_data = np.array([[2, 3], [4, 5]], dtype=np.int32, order='C')
    with pytest.raises(RuntimeError):
        tensor.set_data_ref_numpy(in_data)


def test_set_data_ref_numpy_by_wrong_shape_array():
    """
    test set_data_ref_numpy by wrong shape ndarray.
    """
    tensor = mslite.Tensor()
    tensor.shape = [2, 3]
    tensor.dtype = mslite.DataType.FLOAT32
    in_data = np.array([[2, 3], [4, 5]], dtype=np.float32, order='C')
    with pytest.raises(RuntimeError):
        tensor.set_data_ref_numpy(in_data)

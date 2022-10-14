# Copyright 2022 Huawei Technologies Co., Ltd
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
"""smoke tests for SparseMatrixZeros"""
import pytest
import numpy as np
import mindspore
from mindspore.ops.operations.sparse_ops import SparseMatrixZeros


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_ops_sparse_matrix_zeros_vs_tf_zeros_int32():
    """
    Feature: Test function sparse_matrix_zeros.
    Description: Test CSRTensor matrix softmax compared with tf.sparse_matrix_Zeros.
    Expectation: Success.
    """
    zeros1 = SparseMatrixZeros(mindspore.int32)
    dense_shape_ms = mindspore.Tensor((10, 10))
    outputs_ms = zeros1(dense_shape_ms)
    dense_shape_tf = (10, 10)
    for i, x in enumerate(outputs_ms):
        assert np.all((np.array(x) - dense_shape_tf[i] < 1e-6))

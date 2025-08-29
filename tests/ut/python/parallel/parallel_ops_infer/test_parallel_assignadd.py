# Copyright 2025 Huawei Technologies Co., Ltd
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

import pytest
from mindspore.parallel import Layout
from mindspore.parallel.spmd.ops.parallel_ops_register import get_distributed_op

op = get_distributed_op("AssignAdd")

def test_assignadd_layout_hybrid_parallel():
    """
    Feature: Assignadd hybrid parallel
    Description: Data parallel scenario
    Expectation: Success
    """
    base_device_matrix = (2, 4)
    base_alias_name = ("dp", "mp")
    base_rank_list = list(range(8))

    # Data Parallel (DP)
    x_layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
    x_layout = x_layout("dp", "mp")
    w_layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
    w_layout = w_layout("dp", "mp")

    output_layout = op.infer_layout((x_layout, w_layout))
    print(output_layout.alias_tensor_map)
    expected_map = ("dp", "mp")  # Expected output tensor map
    assert output_layout.alias_tensor_map == expected_map, \
        f"Data Parallel with transpose_a test failed. Expected {expected_map}," \
        f" got {output_layout.alias_tensor_map}"

def test_assignadd_layout_broadcast_value_failed():
    """
    Feature: Assignadd hybrid parallel
    Description: Data parallel scenario
    Expectation: Success
    """
    base_device_matrix = (2, 4)
    base_alias_name = ("dp", "mp")
    base_rank_list = list(range(8))

    # Data Parallel (DP)
    x_layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
    x_layout = x_layout("dp", "mp")
    w_layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
    w_layout = w_layout("dp", "None")

    with pytest.raises(ValueError):
        _ = op.infer_layout((x_layout, w_layout))

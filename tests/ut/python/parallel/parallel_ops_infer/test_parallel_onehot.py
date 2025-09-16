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

from mindspore.parallel import Layout
from mindspore.parallel.spmd.ops.parallel_ops_register import get_distributed_op

op = get_distributed_op("OneHotExt")

def test_onehot_layout_data_parallel():
    """
    Feature: OneHot data parallel
    Description: Data parallel scenario
    Expectation: Success
    """
    base_device_matrix = (2, 4)
    base_alias_name = ("dp", "mp")
    base_rank_list = list(range(8))

    # Data Parallel
    x_layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
    x_layout = x_layout("dp", "None")

    output_layout1 = op.infer_layout((x_layout,), (0,))
    expected_map1 = (-1, 1)
    assert output_layout1.to_dict()["tensor_map"] == expected_map1, \
        f"Data Parallel with axis = 0 test failed. Expected {expected_map1}," \
        f" got {output_layout1.to_dict()['tensor_map']}"

    output_layout2 = op.infer_layout((x_layout,), (-1,))
    expected_map2 = (1, -1)
    assert output_layout2.to_dict()["tensor_map"] == expected_map2, \
        f"Data Parallel with axis = -1 test failed. Expected {expected_map2}," \
        f" got {output_layout2.to_dict()['tensor_map']}"


def test_onehot_layout_tensor_parallel():
    """
    Feature: OneHot tensor parallel
    Description: Tensor parallel scenario
    Expectation: Success
    """
    base_device_matrix = (2, 4)
    base_alias_name = ("dp", "mp")
    base_rank_list = list(range(8))

    # Tensor Parallel
    x_layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
    x_layout = x_layout("mp", "None")

    output_layout1 = op.infer_layout((x_layout,), (0,))
    expected_map1 = (-1, 1)  # Expected output tensor map
    assert output_layout1.to_dict()["tensor_map"] == expected_map1, \
        f"Tensor Parallel axis = 0 test failed. Expected {expected_map1}," \
        f" got {output_layout1.to_dict()['tensor_map']}"

    output_layout2 = op.infer_layout((x_layout,), (-1,))
    expected_map2 = (1, -1)  # Expected output tensor map
    assert output_layout2.to_dict()["tensor_map"] == expected_map2, \
        f"Tensor Parallel axis = -1 test failed. Expected {expected_map2}," \
        f" got {output_layout2.to_dict()['tensor_map']}"


def test_onehot_layout_hybrid_parallel():
    """
    Feature: OneHot hybrid parallel
    Description: Hybrid Parallel scenario
    Expectation: Success
    """
    base_device_matrix = (2, 4)
    base_alias_name = ("dp", "mp")
    base_rank_list = list(range(8))

    # Data and Tensor Parallel
    x_layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
    x_layout = x_layout("dp", "mp")

    output_layout1 = op.infer_layout((x_layout,), (0,))
    expected_map1 = (0, 1)  # Expected output tensor map
    assert output_layout1.to_dict()["tensor_map"] == expected_map1, \
        f"Hybrid Parallel test failed. Expected {expected_map}," \
        f" got {output_layout1.to_dict()['tensor_map']}"

    output_layout2 = op.infer_layout((x_layout,), (-1,))
    expected_map2 = (1, 0)  # Expected output tensor map
    assert output_layout2.to_dict()["tensor_map"] == expected_map2, \
        f"Hybrid Parallel test failed. Expected {expected_map}," \
        f" got {output_layout2.to_dict()['tensor_map']}"

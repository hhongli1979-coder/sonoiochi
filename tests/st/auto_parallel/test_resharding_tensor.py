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
# ============================================================================

from mindspore.nn.paralle.resharding_tensor import ReshardingTensor

import numpy as np
import pytest
import operator
from functools import reduce

from mindspore import Tensor
from mindspore import dtype as mstype


class Layout:
    def __init__(self, dev_matrix, tensor_map, rank_list):
        self.dev_matrix = dev_matrix
        self.tensor_map = tensor_map
        self.rank_list = rank_list


def get_slice_data(full_data, offset):
        area = ()
        for begin, end in offset:
            area += (slice(begin, end),)
        return full_data[area]


def reshard_tensor_func(param_name, full_shape, from_layout, to_layout, to_rank_id):
    reshard = ReshardingTensor(param_name, full_shape, from_layout, to_layout, to_rank_id)
    all_offset = reshard.infer_all_tensor_offset()
    
    # Generate fake from data
    ele_num = reduce(operator.mul, full_shape)
    full_data = np.array(range(ele_num), np.int32).reshape(full_shape)
    from_tensor_map = {}
    for rank, offset in all_offset.items():
        from_tensor_map[rank] = Tensor(get_slice_data(full_data, offset))

    # Transfer and verify
    actual_result = reshard.get_real_tensor(from_tensor_map).asnumpy()
    to_offset = reshard._infer_slice_area_by_rank(to_layout.dev_matrix, to_layout.tensor_map, to_layout.rank_list.index(to_rank_id), full_shape)
    expect_result = get_slice_data(full_data, to_offset)
    assert np.all(actual_result == expect_result)


def test_case1():
    """fully shard <==> fully shard"""
    param_name = "weight"
    full_shape = (64, 64)
    from_layout = Layout(dev_matrix=(2, 2, 2, 2),
                         tensor_map=((1, 2), 0),
                         rank_list=tuple(range(16, 32)))
    to_layout = Layout(dev_matrix=(2, 4),
                       tensor_map=(1, 0),
                       rank_list=tuple(range(8, 16)))
    from_rank_id = 19
    to_rank_id = 14
    reshard_tensor_func(param_name, full_shape, from_layout, to_layout, to_rank_id)
    reshard_tensor_func(param_name, full_shape, to_layout, from_layout, from_rank_id)


def test_case2():
    """fully shard <==> not shard"""
    param_name = "weight"
    full_shape = (64, 64)
    
    from_layout = Layout(dev_matrix=(2, 4, 4),
                       tensor_map=((1, 2), 0),
                       rank_list=tuple(range(32, 64)))
    to_layout = Layout(dev_matrix=(8,),
                         tensor_map=(-1, -1),
                         rank_list=tuple(range(0, 8)))
    from_rank_id = 35
    to_rank_id = 7
    reshard_tensor_func(param_name, full_shape, from_layout, to_layout, to_rank_id)
    reshard_tensor_func(param_name, full_shape, to_layout, from_layout, from_rank_id)


def test_case3():
    """not fully shard <==> not fully shard"""
    param_name = "weight"
    full_shape = (64, 64)
    
    from_layout = Layout(dev_matrix=(2, 4, 4),
                       tensor_map=(1, 0),
                       rank_list=tuple(range(32, 64)))
    to_layout = Layout(dev_matrix=(2, 4, 4),
                         tensor_map=(0, 2),
                         rank_list=tuple(range(0, 32)))
    from_rank_id = 35
    to_rank_id = 7
    reshard_tensor_func(param_name, full_shape, from_layout, to_layout, to_rank_id)
    reshard_tensor_func(param_name, full_shape, to_layout, from_layout, from_rank_id)


def test_case4():
    """Test exception if from_tensor_map miss some rank"""
    param_name = "weight"
    full_shape = (64, 64)
    
    from_layout = Layout(dev_matrix=(2, 4, 4),
                       tensor_map=((1, 2), 0),
                       rank_list=tuple(range(32, 64)))
    to_layout = Layout(dev_matrix=(8,),
                         tensor_map=(-1, -1),
                         rank_list=tuple(range(0, 8)))
    to_rank_id = 7
    reshard = ReshardingTensor(param_name, full_shape, from_layout, to_layout, to_rank_id)
    all_offset = reshard.infer_all_tensor_offset()
    
    # Generate fake from data
    ele_num = reduce(operator.mul, full_shape)
    full_data = np.array(range(ele_num), np.int32).reshape(full_shape)
    from_tensor_map = {}
    pop_rank = 0
    for rank, offset in all_offset.items():
        pop_rank = rank
        from_tensor_map[rank] = Tensor(get_slice_data(full_data, offset))
    from_tensor_map.pop(pop_rank)
    with pytest.raises(ValueError):
        actual_result = reshard.get_real_tensor(from_tensor_map)


def test_case5():
    """Test exception if some rank in from_tensor_map has unexpected data"""
    param_name = "weight"
    full_shape = (64, 64)
    
    from_layout = Layout(dev_matrix=(2, 4, 4),
                       tensor_map=((1, 2), 0),
                       rank_list=tuple(range(32, 64)))
    to_layout = Layout(dev_matrix=(8,),
                         tensor_map=(-1, -1),
                         rank_list=tuple(range(0, 8)))
    to_rank_id = 7
    reshard = ReshardingTensor(param_name, full_shape, from_layout, to_layout, to_rank_id)
    all_offset = reshard.infer_all_tensor_offset()
    
    # Generate fake from data
    ele_num = reduce(operator.mul, full_shape)
    full_data = np.array(range(ele_num), np.int32).reshape(full_shape)
    from_tensor_map = {}
    modify_rank = 0
    for rank, offset in all_offset.items():
        modify_rank = rank
        from_tensor_map[rank] = Tensor(get_slice_data(full_data, offset))
    modify_shape = from_tensor_map[modify_rank].shape
    modify_shape = modify_shape[:-1] + (modify_shape[-1] + 2,)
    from_tensor_map[modify_rank] = Tensor(np.zeros(modify_shape, full_data.dtype))
    with pytest.raises(ValueError):
        actual_result = reshard.get_real_tensor(from_tensor_map)


# if __name__ == "__main__":
#     param_name = "weight"
#     full_shape = (64, 64)
#     from_layout = Layout(dev_matrix=(2, 2, 2, 2),
#                          tensor_map=((1, 2), 0),
#                          rank_list=tuple(range(16, 32)))
#     to_layout = Layout(dev_matrix=(2, 4),
#                        tensor_map=(1, 0),
#                        rank_list=tuple(range(8, 16)))
#     to_rank_id = 14
    
#     ele_num = reduce(operator.mul, full_shape)
#     reshard = ReshardingTensor(param_name, full_shape, from_layout, to_layout, to_rank_id)

#     for i in from_layout.rank_list:
#         print(f"From rank {i}:", reshard._infer_slice_area_by_rank(from_layout.dev_matrix, from_layout.tensor_map, from_layout.rank_list.index(i), full_shape))

#     full_data = Tensor(np.array(range(ele_num)).reshape(full_shape), mstype.int32)

#     for i in [to_rank_id]:
#         to_offset = reshard._infer_slice_area_by_rank(to_layout.dev_matrix, to_layout.tensor_map, to_layout.rank_list.index(i), full_shape)
#         print(f"To rank {i}:", to_offset)
#     all_offset = reshard.infer_all_tensor_offset()
#     for rank_id in all_offset:
#         print(f"Union rank {rank_id}: {all_offset[rank_id]}")  
    
#     from_tensor_map = {}
#     for rank, offset in all_offset.items():
#         from_tensor_map[rank] = get_slice_data(full_data, offset)
    
#     actual_result = reshard.get_real_tensor(from_tensor_map).asnumpy()
#     expect_result = get_slice_data(full_data, to_offset).asnumpy()

#     # print(f"actual_result: {actual_result}")
#     # print(f"expect_result: {expect_result}")
#     print(f"Transfer correct: {np.allclose(actual_result, expect_result)}")
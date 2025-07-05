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

import numpy as np
from functools import reduce
import operator

from mindspore import Tensor, context

context.set_context(device_target="CPU")


class ReshardingTensor:
    """
    Resharding tensor if
    Args:
        param_name (str): The parameter name, not including the prefix of pp stage id.
        full_shape (tuple[int]): The full shape of tensor.
        from_layout (Layout): The source layout. Including dev_matrix, tensor_map and rank_list.
                              If rank_list is None, supposed this parameter allocated in [0, dev_num).
        to_layout (Layout): The target layout.
        to_rank_id (int): The rank_id that you want to get after resharding.
    """
    def __init__(self, param_name, full_shape, from_layout, to_layout, to_rank_id):
        self.check_layout(from_layout, 'from_layout')
        self.check_layout(to_layout, 'to_layout')

        self.param_name = param_name
        self.full_shape = full_shape
        from_layout_dict = from_layout.to_dict()
        to_layout_dict = to_layout.to_dict()
        self.from_dev_matrix = from_layout_dict["device_matrix"]
        self.from_tensor_map = from_layout_dict["tensor_map"]
        self.from_rank_list = from_layout_dict["rank_list"]
        self.to_dev_matrix = to_layout_dict["device_matrix"]
        self.to_tensor_map = to_layout_dict["to_tensor_map"]
        self.to_rank_list = to_layout_dict["rank_list"]
        self.to_rank_id = to_rank_id

        self.from_dev_num = len(self.from_rank_list)
        self.to_dev_num = len(self.to_rank_list) # TODO: useless
        
        self.inner_from_rank_list = range(self.from_dev_num)
        self.inner_to_rank_id = self.to_rank_list.index(self.to_rank_id)

        # compute deredundancy rank list for from_layout
        self.inner_deredundancy_from_rank_list = self._infer_inner_deredundancy_rank_list_by_from_layout()
        self.global_union_area_map = {}

    @staticmethod
    def check_layout(layout, name):
        if not hasattr(layout, 'dev_matrix') or not hasattr(layout, 'tensor_map') or not hasattr(layout, 'rank_list'):
            raise ValueError(f"The {name} must be contain attribute dev_matrix, tensor_map and rank_list.")
        
        def check_type_is_tuple_or_list(obj, obj_name):
            if not isinstance(obj, (tuple, list)):
                raise TypeError(f"For {name}, the type of {obj_name} must be tuple or list, but got {type(obj)}")

        check_type_is_tuple_or_list(layout.dev_matrix, 'dev_matrix')
        check_type_is_tuple_or_list(layout.tensor_map, 'tensor_map')
        check_type_is_tuple_or_list(layout.rank_list, 'rank_list')

        dev_num = reduce(operator.mul, layout.dev_matrix)
        if len(layout.rank_list) != dev_num:
            raise ValueError(f"For {name}, the size of rank_list must be equal to device num which be used in dev_matrix, "
                              "but got {len(layout.rank_list)} and {dev_num}")

    def _infer_inner_deredundancy_rank_list_by_from_layout(self):
        """Infer the inner deredundancy rank list by from layout"""
        inner_deredundancy_rank_list = []
        dev_id_map_none = []
        from_dev_map = set()
        dev_dim = len(self.from_dev_matrix)
        for map_dev in self.from_tensor_map:
            if isinstance(map_dev, (list, tuple)):
                for map_dev_inner in map_dev:
                    from_dev_map.add(dev_dim - map_dev_inner - 1)
            else:
                from_dev_map.add(dev_dim - map_dev - 1)
        for rank_id in self.inner_from_rank_list:
            dev_id_list = self._rank_id_to_dev_id_list(self.from_dev_matrix, rank_id)
            if any([dim not in from_dev_map and dev_id_list[dim] > 0 for dim in range(dev_dim)]):
                continue
            inner_deredundancy_rank_list.append(rank_id)
        return inner_deredundancy_rank_list

    def load_tensor(self):
        pass

    def infer_all_tensor_offset(self): # -> dict[int: (str, tuple[tuple[int]])]:
        """Return the offset of each slice which is needed by target tensor."""
        self.to_area = self._infer_slice_area_by_rank(self.to_dev_matrix, self.to_tensor_map, self.inner_to_rank_id, self.full_shape)
        
        self.global_union_area_map = {}
        local_union_ares_map = {}
        for inner_rank_id in self.inner_deredundancy_from_rank_list:
            from_area = self._infer_slice_area_by_rank(self.from_dev_matrix, self.from_tensor_map, inner_rank_id, self.full_shape)
            union_area = self._union(from_area, self.to_area)
            if union_area is not None:
                self.global_union_area_map[self.from_rank_list[inner_rank_id]] = union_area
                local_union_ares_map = tuple((union_range[0] - from_range[0], union_range[1] - from_range[0])
                                             for union_range, from_range in zip(union_area, from_area))
        return local_union_ares_map
    
    def get_real_tensor(self, from_tensor_map: dict):
        """
        Inputs:
            from_tensor_map (dict[int: tensor]): The map of rank_id and slice_tensor.
        Returns:
            The real tensor after resharding for target rank.
        """
        if not from_tensor_map:
            raise ValueError(f"The input of from_tensor_map cannot be empty")
        for from_rank_id, from_area in self.global_union_area_map.items():
            if from_rank_id not in from_tensor_map:
                raise ValueError(f"Cannot found slice data from rank {from_rank_id}, please pass all slices" 
                                  "according to the return value of `infer_all_tensor_offset`.")
            expect_shape = tuple([end - start for start, end in from_area])
            if expect_shape != from_tensor_map[from_rank_id].shape:
                raise ValueError(f"The expected shape of the slice from rank0 is {expect_shape}, but the actual shape "
                                 f"is {from_tensor_map[from_rank_id].shape}. Please pass a slice according to the return "
                                  "value of `infer_all_tensor_offset`.")

        to_slice_shape = [end - start for start, end in self.to_area]
        dtype = list(from_tensor_map.values())[0].dtype
        real_tensor = Tensor(np.zeros(to_slice_shape), dtype)
        for from_rank_id, from_slice_param in from_tensor_map.items():
            from_area = self.global_union_area_map[from_rank_id]
            assign_area = ()
            for from_axis, to_axis in zip(from_area, self.to_area):
                assign_area += (slice(from_axis[0] - to_axis[0], from_axis[1] - to_axis[0]),)
            real_tensor[assign_area] = from_slice_param
        return real_tensor
    
    @staticmethod
    def _rank_id_to_dev_id_list(dev_matrix, rank_id):
        """Infer dev id list by rank_id and dev_matrix"""
        dims = len(dev_matrix)
        dev_id_list = [0] * dims
        for i in range(dims - 1, -1, -1):
            dev_id_list[i] = rank_id % dev_matrix[i]
            rank_id = rank_id // dev_matrix[i]
        return dev_id_list

    def _infer_slice_area_by_rank(self, dev_matrix, tensor_map, rank_id: int, full_shape: tuple): # -> tuple[tuple[int]]:
        """Return the range of each axis from full tensor for slice in current rank."""
        _get_dev_num_alone_dim = lambda matrix, dim: dev_matrix[-dim - 1] if dim != -1 else 1
        
        dims = len(full_shape)
        dev_id_list = self._rank_id_to_dev_id_list(dev_matrix, rank_id)
        area = []
        for axis in range(dims):
            mapping = tensor_map[axis]
            if isinstance(mapping, int):
                mapping = (mapping,)
            split_num = 1
            for dim in mapping:
                split_num *= _get_dev_num_alone_dim(dev_matrix, dim)
            
            slice_id = 0
            coef = 1
            for dim in reversed(mapping):
                if dim == -1:
                    continue
                slice_id += dev_id_list[-dim - 1] * coef
                coef *= _get_dev_num_alone_dim(dev_matrix, dim)
            slice_size = full_shape[axis] // split_num
            start = slice_id * slice_size
            end = start + slice_size
            area.append((start, end))
        return area

    @staticmethod
    def _union(areaA: tuple, areaB: tuple) -> tuple: # -> tuple[tuple[int]]:
        """Return the union area."""
        def is_valid_axis_list(axis_list):
            if not isinstance(axis_list, (tuple, list)):
                raise TypeError(f"The range must be tuple.")
            for axis_range in axis_list:
                if not isinstance(axis_range, (tuple, list)) or len(axis_range) != 2:
                    raise TypeError(f"Each ele in axis list must be tuple and its size must be 2.")

        is_valid_axis_list(areaA)
        is_valid_axis_list(areaB)
        if (len(areaA) != len(areaB)):
            raise ValueError(f"The length of a and b must be the same, but got {len(areaA)} and {len(areaB)}.")
        ret = []
        for axis_range_a, axis_range_b in zip(areaA, areaB):
            left = max(axis_range_a[0], axis_range_b[0])
            right = min(axis_range_a[1], axis_range_b[1])
            if left >= right:
                return None
            ret.append((left, right))
        return ret

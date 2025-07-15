# Copyright 2023-2025 Huawei Technologies Co., Ltd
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
"""shard"""

import mindspore as ms
from mindspore.parallel.shard import _tensor_strategy
from mindspore._c_expression import TensorTransform
from mindspore import log as logger
from mindspore.communication import get_rank, create_group

_tensor_transform = TensorTransform.get_instance()


_REDISTRIBUTION_GROUP_CACHE = []


def _get_comm_group(rank_list):
    """_get_comm_group"""
    global _REDISTRIBUTION_GROUP_CACHE
    hash_str_rank_list = '-'.join([str(rank) for rank in rank_list])
    group_name = f"{len(rank_list)}-{hash_str_rank_list}"
    if group_name not in _REDISTRIBUTION_GROUP_CACHE:
        logger.warning(f"Create hccl comm group {group_name} for rank list {rank_list}")
        create_group(group_name, rank_list)
        _REDISTRIBUTION_GROUP_CACHE.append(group_name)
    return group_name


def _construct_reshape(x, *args):
    """args: (*shape)"""
    return x.view(args)


def _construct_all_concat(x, *args):
    """args: (*rank_list, concat_dim)"""
    rank_list = list(args[0:-1])
    concat_dim = args[-1]
    group = _get_comm_group(rank_list)
    empty_tensor = [ms.mint.empty(x.shape, dtype=x.dtype) for _ in rank_list]
    x = x.contiguous()
    _ = ms.mint.distributed.all_gather(empty_tensor, x, group)
    return ms.mint.concat(empty_tensor, concat_dim)


def _construct_strided_slice(x, *args):
    """args: (begin, end, strides)"""
    dims = len(args) // 3
    return ms.ops.strided_slice(x, args[0: dims], args[dims: 2*dims], args[2*dims:])


_construct_op_operator = {
    "Reshape": _construct_reshape,
    "AllConcat": _construct_all_concat,
    "StridedSlice": _construct_strided_slice
}


def _construct_layout_tuple_for_transform_operator_list(from_layout, to_layout, from_slice_shape):
    """_construct_layout_tuple_for_transform_operator_list"""
    from_full_shape = ()
    from_layout_dict = from_layout.to_dict()
    to_layout_dict = to_layout.to_dict()
    param_strategy = _tensor_strategy(from_layout_dict["device_matrix"], from_layout_dict["tensor_map"])
    for i, item in enumerate(from_slice_shape):
        from_full_shape += (item * param_strategy[i],)  # TODO: Solve layout split multi dim

    from_layout_tuple = (from_layout_dict["device_matrix"], from_layout_dict["tensor_map"], list(from_full_shape))
    to_layout_tuple = (to_layout_dict["device_matrix"], to_layout_dict["tensor_map"], list(from_full_shape))  # TODO: 考虑reshape的场景
    return from_layout_tuple, to_layout_tuple


def print_transform_operator(transform_operator_list):
    """print_transform_operator"""
    logger.warning(f"Transform operator list size: {len(transform_operator_list)}")
    for i, transform_operator in enumerate(transform_operator_list):
        logger.warning(f"[{i}] {transform_operator[0]}: {transform_operator[1]}")


class TensorRedistribution:
    """
    TensorRedistribution.
    """
    def __init__(self):
        self.is_init = False
        self.rank_list = None # rank_list for current stage
        self.rank_id = None # current rank_lid
        self._transform_cache = {}

    def redistribution(self, x, to_layout):
        """ tensor redistribution """
        from_layout = x.layout
        if not self.is_init:
            self.rank_id = get_rank()
            self.rank_list = from_layout.rank_list
            if self.rank_list != to_layout.rank_list:
                raise ValueError(f"The from_layout rank list: {self.rank_list} is not equal to "
                                 f"to_layout rank list: {to_layout.rank_list}")
            self.is_init = True

        from_slice_shape = x.shape

        transform_operator_list = self._infer_transform_operator_list(from_layout, to_layout, from_slice_shape)
        # print_transform_operator(transform_operator_list)
        if not transform_operator_list:
            return x
        for transform_operator in transform_operator_list:
            x = _construct_op_operator[transform_operator[0]](x, *transform_operator[1])
        if x.layout is None:
            x.layout = to_layout
        return x

    def _infer_transform_operator_list(self, from_layout, to_layout, from_slice_shape):
        """infer transform operator list"""
        key = from_layout.compact_str + to_layout.compact_str + str(from_slice_shape) + \
              str(self.rank_id)
        if key not in self._transform_cache:
            from_layout_tuple, to_layout_tuple = \
                _construct_layout_tuple_for_transform_operator_list(from_layout, to_layout, from_slice_shape)
            self._transform_cache[key] = \
                _tensor_transform.transform_tensor_sharding(from_layout_tuple, to_layout_tuple, self.rank_list,
                                                            False, self.rank_id)
        return self._transform_cache[key]


_tensor_redistribution = TensorRedistribution()

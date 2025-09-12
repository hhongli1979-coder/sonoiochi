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
"""checkpint strategy info extraction"""

import copy
from collections import defaultdict
from typing import List, Dict, Tuple

from mindspore.parallel.shard import _DistributedTensorInfo


class ShardedBase:
    """
    Transform distributed strategy of a network.

    Args:
        distributed_info (Dict): The distributed strategy of a network.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> from mindspore import nn
        >>> from mindspore.train import Model
        >>> from mindspore.parallel.auto_parallel import AutoParallel
        >>> from mindspore.parallel.layout_exact import ShardedBase
        >>>
        >>> # Define the network structure of LeNet5. Refer to
        >>> # https://gitee.com/mindspore/docs/blob/master/docs/mindspore/code/lenet.py
        >>> with no_init_parameters():
        >>>     net = LeNet5()
        >>>     optim = nn.Momentum(params=net.trainable_params(), learning_rate=0.1, momentum=0.9)
        >>> loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True)
        >>> train_net = AutoParallel(net, parallel_mode="semi_auto")
        >>> model = Model(network=train_net, loss_fn=loss, optimizer=optim, metrics=None)
        >>> # Create the dataset taking MNIST as an example. Refer to
        >>> # https://gitee.com/mindspore/docs/blob/master/docs/mindspore/code/mnist.py
        >>> dataset = create_dataset()
        >>> model.train(2, dataset)
        >>> local_info = parallel_net.get_cur_params_metadata()
        >>> result = ShardedBase()(local_info.values())
        >>> print("local_rank ", result.to_dict())
    """

    def __init__(self):
        self._param_name: List[str] = []
        self._param_type: List[type] = []
        self._local_shape: List[Tuple[int, ...]] = []
        self._axis_fragmentations: List[Tuple[int, ...]] = []
        self._global_shape: List[Tuple[int, ...]] = []
        self._global_offset: List[Tuple[int, ...]] = []
        self._replica_id: List[int] = []
        self._has_param = True

    def __call__(self, param_infos: List[Dict]):
        if param_infos is None:
            self._has_param = False
            return copy.deepcopy(self)
        for param_dict in param_infos:
            for param_name, (cur_layout, param_type, cur_shape) in param_dict.items():
                self._process_single_param(param_name, cur_layout, param_type, cur_shape)
        return copy.deepcopy(self)

    def _process_single_param(self, param_name, cur_layout, param_type, cur_shape):
        """Converts the layout information of a parameter."""
        self._param_name.append(param_name)
        self._param_type.append(param_type)
        self._global_shape.append(cur_shape)
        distributed_info = _DistributedTensorInfo(cur_layout)
        cur_stra = distributed_info.sharding_strategy
        self._axis_fragmentations.append(tuple(int(x) for x in cur_stra))
        self._local_shape.append(tuple(int(s // c) for s, c in zip(cur_shape, cur_stra)))
        cur_layout_dict = cur_layout.to_dict()
        self._process_layout_info(cur_layout_dict)

    def _process_layout_info(self, cur_layout_dict):
        """Processing layout information of a parameter."""
        cur_dev_matrix = cur_layout_dict.get("device_matrix")
        cur_alias_name = cur_layout_dict.get("alias_name")
        cur_tensor_map = cur_layout_dict.get("tensor_map")
        cur_rank_list = cur_layout_dict.get("rank_list")

        dev_arrange = self._alias_name_with_rank_id(cur_dev_matrix, cur_alias_name, cur_rank_list)
        flat_tensor_map = self._flatten_tensor_map(cur_tensor_map)
        alias_rank_stride = self._tensor_map_with_rank_id(cur_dev_matrix, flat_tensor_map, cur_alias_name, dev_arrange)
        rank_slice_table = self._rank_id_with_slice_id(alias_rank_stride)
        self._rank_id_with_replicate_id(rank_slice_table)

    def _alias_name_with_rank_id(self, cur_dev_matrix, cur_alias_name, cur_rank_list) -> Dict:
        """Alias_name vs Rank_list, fill with 0 or 1, from right to left."""
        alias_slice_rank_dict = {}
        stride = [1] * len(cur_dev_matrix)
        for dev_dim in range(len(cur_dev_matrix) - 1, -1, -1):
            axis_alias_name = cur_alias_name[dev_dim]
            axis_dev_num = cur_dev_matrix[dev_dim]
            if dev_dim == len(cur_dev_matrix) - 1:
                stride[dev_dim] = 1
            else:
                stride[dev_dim] = stride[dev_dim + 1] * cur_dev_matrix[dev_dim + 1]
            cur_stride = stride[dev_dim]
            if axis_dev_num == 1:
                axis_rank_table = [0] * len(cur_rank_list)
                alias_slice_rank_dict[axis_alias_name] = [axis_dev_num, axis_rank_table]
                continue
            axis_rank_table = []
            j = 0
            while j < len(cur_rank_list):
                for i in range(axis_dev_num):
                    axis_rank_table.extend([i] * cur_stride)
                j += cur_stride * axis_dev_num
            alias_slice_rank_dict[axis_alias_name] = [axis_dev_num, axis_rank_table]

        return alias_slice_rank_dict

    def _flatten_tensor_map(self, cur_tensor_map) -> List:
        """Flatten tensor_map."""
        if len(cur_tensor_map) == 1 and isinstance(cur_tensor_map[0], (list, tuple)):
            cur_tensor_map = cur_tensor_map[0]
        flat_tensor_map = []
        for item in cur_tensor_map:
            if isinstance(item, (list, tuple)):
                flat_tensor_map.extend(self._flatten_tensor_map(item))
            else:
                flat_tensor_map.append(item)
        return flat_tensor_map

    def _tensor_map_with_rank_id(self, cur_dev_matrix, flat_tensor_map, cur_alias_name, dev_arrange) -> List:
        """Tensor_map vs Rank_list, from right to left."""
        alias_rank_stride = [None] * len(flat_tensor_map)
        rank_num = len(next(iter(dev_arrange.values()))[1])
        dev_arrange[None] = [1, [0] * rank_num]
        axis_dev_num = [1] * len(flat_tensor_map)
        stride = [1] * len(flat_tensor_map)
        axis_rank_table = [None] * len(flat_tensor_map)
        for pos in range(len(flat_tensor_map) - 1, -1, -1):
            tensor_map_dim = flat_tensor_map[pos]
            if tensor_map_dim == -1:
                alias = None
            else:
                dev_dim = len(cur_dev_matrix) - 1 - tensor_map_dim
                alias = cur_alias_name[dev_dim]
            axis_dev_num[pos] = dev_arrange[alias][0]
            axis_rank_table[pos] = dev_arrange[alias][1]
            if pos == len(flat_tensor_map) - 1:
                stride[pos] = 1
            else:
                stride[pos] = stride[pos + 1] * axis_dev_num[pos + 1]
            alias_rank_stride[pos] = [axis_rank_table[pos], stride[pos]]
        return alias_rank_stride

    def _rank_id_with_slice_id(self, alias_rank_stride) -> List:
        """Rank_id vs Slice_id, rank_id ranges from 0 to dev_num."""
        cur_global_offset: Tuple[int, ...] = ()
        rank_num = len(alias_rank_stride[0][0])
        rank_slice_table = [None] * rank_num
        for i in range(rank_num):
            slice_num = 0
            for _, elem in enumerate(alias_rank_stride):
                stride = elem[1]
                cur_rank = elem[0][i]
                slice_num += stride * cur_rank
            rank_slice_table[i] = slice_num
        cur_global_offset += tuple(int(x) for x in rank_slice_table)
        self._global_offset.append(cur_global_offset)
        return rank_slice_table

    def _rank_id_with_replicate_id(self, rank_slice_table: List[int]) -> None:
        """Rank_id vs Replica_id, rank_id ranges from 0 to dev_num."""
        slice_cnt: Dict[int, int] = defaultdict(int)
        cur_replica_id: List[int] = []
        for _, slice_id in enumerate(rank_slice_table):
            replica_id = slice_cnt[slice_id]
            slice_cnt[slice_id] += 1
            cur_replica_id.append(replica_id)
        self._replica_id.append(cur_replica_id)

    def to_dict(self):
        """Transform ShardedBase to a dictionary."""
        result = None
        if self._has_param:
            result = {"param_name": self._param_name, "value_type": self._param_type, "local_shape": self._local_shape,
                      "global_shape": self._global_shape, "axis_fragmentations": self._axis_fragmentations,
                      "global_offset": self._global_offset, "replica_id": self._replica_id}
        return result

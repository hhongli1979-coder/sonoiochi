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

import re
import copy
from collections import defaultdict
import numpy as np
from typing import List, Dict, Tuple

import mindspore as ms
from mindspore import log as logger
from mindspore import Tensor, nn, ops, context
from mindspore.parallel.shard import Layout, _DistributedTensorInfo
from mindspore.common.api import _cell_graph_executor
from parallel.auto_parallel_interface._utils import init_hccl, set_parallel_mode, find_ir_file_path

context.set_context(mode=ms.GRAPH_MODE)


class ShardedBase:
    def __init__(self):
        self._local_shape: List[Tuple[int, ...]] = []
        self._axis_fragmentations: List[Tuple[int, ...]] = []
        self._global_shape: List[Tuple[int, ...]] = []
        self._global_offset: List[Tuple[int, ...]] = []
        self._replica_id: List[int] = []

    def __call__(self, param_infos: List[Dict]):
        for param_dict in param_infos:
            for param, (cur_layout, cur_shape) in param_dict.items():
                distributed_info = _DistributedTensorInfo(cur_layout)
                cur_stra = distributed_info.sharding_strategy
                self._axis_fragmentations.append(tuple(int(x) for x in cur_stra))
                logger.info("param = ", param, "cur_shape = ", cur_shape)
                self._local_shape.append(cur_shape)
                self._global_shape.append(tuple(int(s * c) for s, c in zip(cur_stra, cur_shape)))

                cur_layout_dict = cur_layout.to_dict()
                logger.info("cur_layout_dict = ", cur_layout_dict)
                cur_dev_matrix = cur_layout_dict.get("device_matrix")
                cur_alias_name = cur_layout_dict.get("alias_name")
                cur_tensor_map = cur_layout_dict.get("tensor_map")
                cur_rank_list = cur_layout_dict.get("rank_list")

                # step1, alias_name vs rank_list
                cur_dev_arrange = self.alias_name_with_rank_id(cur_dev_matrix, cur_alias_name, cur_rank_list)
                # flatten tensor_map
                flat_tensor_map = self.flatten_tensor_map(cur_tensor_map)
                # step2, tensor_map vs rank_list
                alias_slice_rank = self.tensor_map_with_rank_id(cur_dev_matrix, flat_tensor_map, cur_alias_name,
                                                                cur_dev_arrange)
                # step3, rank_id vs slice_id
                dev_slice_table = self.rank_id_with_slice_id(cur_rank_list, alias_slice_rank)
                # step4, rank_id vs replicate_id
                self.rank_id_with_replicate_id(dev_slice_table)

        return copy.deepcopy(self)

    def alias_name_with_rank_id(self, cur_dev_matrix, cur_alias_name, cur_rank_list) -> Dict:
        """Alias_name vs Rank_list, fill with 0 or 1, from right to left."""
        # {alias_name: [slice_num, rank_list]}
        alias_slice_rank_dict = {}
        base = None
        exp = 0

        for i in range(len(cur_dev_matrix) - 1, -1, -1):
            alias_name = cur_alias_name[i]
            dev_slice_num = cur_dev_matrix[i]

            if base is None and dev_slice_num != 1:
                base = dev_slice_num

            if dev_slice_num == 1:
                rank_num_list = [0] * len(cur_rank_list)
                alias_slice_rank_dict[alias_name] = [dev_slice_num, [0] * len(cur_rank_list)]
                continue

            rank_num_list = []
            min_step = base ** exp
            j = 0
            while j < len(cur_rank_list):
                for i in range(dev_slice_num):
                    rank_num_list.extend([i] * min_step)
                j += dev_slice_num * min_step
            exp += 1
            alias_slice_rank_dict[alias_name] = [dev_slice_num, rank_num_list]

        return alias_slice_rank_dict

    def flatten_tensor_map(self, cur_tensor_map) -> List:
        """Flatten tensor_map."""
        # 'tensor_map': (1, (4, 2), 0, -1, 3) -> (1, 4, 2, 0, -1, 3)
        if len(cur_tensor_map) == 1 and isinstance(cur_tensor_map[0], (list, tuple)):
            cur_tensor_map = cur_tensor_map[0]
        flat_tensor_map = []
        for item in cur_tensor_map:
            if isinstance(item, (list, tuple)):
                flat_tensor_map.extend(self.flatten_tensor_map(item))
            else:
                flat_tensor_map.append(item)
        return flat_tensor_map

    def tensor_map_with_rank_id(self, cur_dev_matrix, cur_tensor_map, cur_alias_name, dev_arrange) -> Dict:
        """Tensor_map vs Rank_list, from right to left."""
        # {alias_name: [slice_num, rank_list]}
        alias_slice_rank = {}
        rank_num = len(next(iter(dev_arrange.values()))[1])
        for pos in range(len(cur_tensor_map) - 1, -1, -1):
            axis_id = cur_tensor_map[pos]
            if axis_id == -1:
                alias = None
                slice_num = 1
                cur_num_list = [0] * rank_num
            else:
                index = len(dev_arrange) - 1 - axis_id
                alias = cur_alias_name[index]
                slice_num = cur_dev_matrix[index]
                cur_num_list = dev_arrange[alias][1]
            alias_slice_rank[alias] = [slice_num, cur_num_list]

        return alias_slice_rank

    def rank_id_with_slice_id(self, cur_rank_list, tensor_dev_table) -> List:
        """Rank_id vs Slice_id, rank_id ranges from 0 to dev_num."""
        cur_global_offset: Tuple[int, ...] = ()

        base = None
        for i in range(len(tensor_dev_table) - 1, -1, -1):
            key_index = len(tensor_dev_table) - 1 - i
            key = list(tensor_dev_table.keys())[key_index]
            cur_slice = tensor_dev_table[key][0]
            if base is None and cur_slice != 1:
                base = cur_slice
                break

        dev_slice_table = [None] * len(cur_rank_list)
        for i in range(len(cur_rank_list)):
            slice_num = 0
            exp = 0
            for j in range(len(tensor_dev_table)):
                key = list(tensor_dev_table.keys())[j]
                dev_slice = tensor_dev_table[key][0]
                if dev_slice == 1:
                    continue
                value = tensor_dev_table[key][1][i]
                index = base ** exp
                cur_val = value * index
                slice_num += cur_val
                exp += 1
            dev_slice_table[i] = slice_num

        cur_global_offset += tuple(int(x) for x in dev_slice_table)
        self._global_offset.append(cur_global_offset)
        return dev_slice_table

    def rank_id_with_replicate_id(self, dev_slice_table: List[int]) -> None:
        """Rank_id vs Replica_id."""
        slice_cnt: Dict[int, int] = defaultdict(int)
        cur_replica_id: List[int] = []

        for slice_id in dev_slice_table:
            replica_id = slice_cnt[slice_id]
            slice_cnt[slice_id] += 1
            cur_replica_id.append(replica_id)
        self._replica_id.append(cur_replica_id)

    def to_dict(self):
        """Transform ShardedBase to a dictionary."""
        return {"local_shape": self._local_shape, "global_shape": self._global_shape,
                "global_offset": self._global_offset,
                "axis_fragmentations": self._axis_fragmentations, "repilca_id": self._replica_id}


class Net(nn.Cell):
    def __init__(self, in_layout=None):
        super(Net, self).__init__()

        def test_function(x):
            x = ops.abs(x)
            return x

        self.test_fn = ms.shard(test_function, in_strategy=in_layout)

    def construct(self, x):
        x = self.test_fn(x)
        return x


def compile_net(net: nn.Cell, parallel_config, *inputs):
    net.set_train()
    net = set_parallel_mode(net, parallel_config)
    phase, _ = _cell_graph_executor.compile(net, *inputs)
    return phase


def extract_return_shapes(file_path):
    shapes = []
    expect_shape_line = False

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()

            if line.startswith("Return("):
                expect_shape_line = True
                continue

            if expect_shape_line:
                expect_shape_line = False
                matches = re.findall(r'<Tensor\[\w+\],\s*\(([\d,\s]+)\)>', line)
                for match in matches:
                    shape = tuple(int(x.strip()) for x in match.split(','))
                    shapes.append(shape)

    return shapes


def shard_net(case_name, in_strategy, param, device_num=8):
    init_hccl(global_rank=0, device_num=device_num)
    ir_graph_path = f"./test_auto_parallel/{case_name}"
    context.set_context(save_graphs=True, save_graphs_path=ir_graph_path)
    net = Net(in_strategy)
    parallel_config = {"parallel_mode": "semi_auto", "dataset_strategy": "full_batch"}
    compile_net(net, parallel_config, param)
    validate_ir = find_ir_file_path(ir_graph_path, "validate")
    shapes = extract_return_shapes(validate_ir)
    return shapes


def test_layout_shard_once():
    """
    Feature: Test layout transform.
    Description: each axis of tensor shard once.
    Expectation: get param_info correctly.
    """
    # all param info
    param_infos = []

    # param0 full shard with 8X1
    param0 = Tensor(np.arange(8).reshape(1, 2, 1, 2, 2), dtype=ms.int32)
    device_matrix = (2, 1, 2, 2, 1)
    alias_name = ('a', 'b', 'c', 'd', 'e')
    layout = Layout(device_matrix, alias_name)
    tensor_map = ('b', 'd', 'e', 'c', 'a')
    layout0 = layout(*tensor_map)
    in_strategy0 = (layout0,)
    shapes = shard_net("param0", in_strategy0, param0)
    local_shape0 = shapes[0]
    param_dict0 = {"param0": (layout0, local_shape0)}
    param_infos.append(param_dict0)

    # param1 full shard with 4X2
    param1 = Tensor(np.arange(8).reshape(1, 2, 1, 4))
    device_matrix = (4, 1, 1, 2, 1)
    alias_name = ('a', 'b', 'c', 'd', 'e')
    layout = Layout(device_matrix, alias_name)
    tensor_map = ('b', 'd', 'e', 'a')
    layout1 = layout(*tensor_map)
    in_strategy1 = (layout1,)
    shapes = shard_net("param1", in_strategy1, param1)
    local_shape1 = shapes[0]
    param_dict1 = {"param1": (layout1, local_shape1)}
    param_infos.append(param_dict1)

    # param2 not full shard
    param2 = Tensor(np.arange(4).reshape(1, 1, 2, 2))
    device_matrix = (2, 1, 2, 2, 1)
    alias_name = ('a', 'b', 'c', 'd', 'e')
    layout = Layout(device_matrix, alias_name)
    tensor_map = ('b', 'e', 'c', 'a')
    layout2 = layout(*tensor_map)
    in_strategy2 = (layout2,)
    shapes = shard_net("param2", in_strategy2, param2)
    local_shape2 = shapes[0]
    param_dict2 = {"param2": (layout2, local_shape2)}
    param_infos.append(param_dict2)

    # transfer layout info to_dict
    result = ShardedBase()(param_infos)
    print(result.to_dict())


def test_layout_shard_repeatedly():
    """
    Feature: Test layout transform.
    Description: some axis of tensor is sharded repeatedly.
    Expectation: get param_info correctly.
    """
    # all param info
    param_infos = []

    # param0 full shard with None
    param0 = Tensor(np.arange(64).reshape(2, 4, 4, 2, 1))
    device_matrix = (2, 1, 2, 2, 1)
    alias_name = ('a', 'b', 'c', 'd', 'e')
    layout = Layout(device_matrix, alias_name)
    layout0 = layout('d', ('a', 'c'), 'e', 'None', 'b')
    in_strategy0 = (layout0,)
    shapes = shard_net("param0", in_strategy0, param0)
    local_shape0 = shapes[0]
    param_dict0 = {"param0": (layout0, local_shape0)}
    param_infos.append(param_dict0)

    # param1 not full shard, axis1 is sharded repeatedly
    param1 = Tensor(np.arange(16).reshape(1, 2, 8, 1))
    device_matrix = (4, 1, 2, 2, 1)
    alias_name = ('a', 'b', 'c', 'd', 'e')
    layout = Layout(device_matrix, alias_name)
    layout1 = layout('b', 'd', ('a', 'c', 'None'), 'e')
    in_strategy1 = (layout1,)
    shapes = shard_net("param1", in_strategy1, param1, 16)
    local_shape1 = shapes[0]
    param_dict1 = {"param1": (layout1, local_shape1)}
    param_infos.append(param_dict1)

    # transfer layout info to_dict
    result = ShardedBase()(param_infos)
    print(result.to_dict())

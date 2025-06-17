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
"""checkpint strategy info"""

from itertools import chain
from typing import Sequence, Union, Tuple, List, Dict
from types import SimpleNamespace
import numpy as np

from mindspore import log as logger
from mindspore._c_expression import StrategyInfo
from mindspore._c_expression import StrategyLayout
from mindspore.parallel.shard import Layout

StrOrTuple = Union[str, Tuple["StrOrTuple", ...], List["StrOrTuple"]]


class _NetStrategyInfo:
    """
    Describe the strategy information of a network.

    Args:
        Network name(str).
    """

    def __init__(self, network):
        self._strategy_layout_handle = StrategyLayout.get_instance()
        self._network = network

    def check_strategy_layout_handle(self):
        """
        Check strategy layout handle.

        Raises:
            ValueError: If the strategy layout handle is none.
        """
        if self._strategy_layout_handle is None:
            raise ValueError("Strategy layout handle is none in parallel_strategy_checkpoint!!!")

    def get_rank_layout(self, rank_id=None):
        """Get params of the network, global rank or special rank, interface."""
        self.check_strategy_layout_handle()
        raw_global_layout = self._strategy_layout_handle.global_layout()
        if all(not layout for layout in raw_global_layout.values()):
            return None
        global_layout = self._extract_layout_metadata(raw_global_layout)
        if rank_id is not None:
            cur_rank_layout = {rank_id: global_layout[rank_id]}
            self._layout_to_string(cur_rank_layout)
            return cur_rank_layout
        self._layout_to_string(global_layout)
        return global_layout

    def get_local_rank_layout(self):
        """Get local rank params of the network, {param_name: param_info[layout]}."""
        self.check_strategy_layout_handle()
        raw_local_layout = self._strategy_layout_handle.local_layout()
        if all(not layout for layout in raw_local_layout.values()):
            return None
        local_layout = self._extract_layout_metadata(raw_local_layout)
        self._layout_to_string(local_layout)
        return local_layout

    def _extract_layout_metadata(self, layout) -> Dict:
        """Return new layout of special network."""
        origin_layout = self._get_param_layout_shape_type(layout)
        new_layout = {}
        for rank_id, param_dict in origin_layout.items():
            new_param_info = {}
            for param_name, param_info in param_dict.items():
                new_param_layout = self._layout_process(param_info)
                new_param_info[param_name] = new_param_layout
            new_layout[rank_id] = new_param_info
        return new_layout

    # pylint: disable=too-many-locals
    def _get_param_layout_shape_type(self, layout: Dict[int, Dict[str, StrategyInfo]]) -> Dict[int, Dict[str, Dict]]:
        """Get origin local params of special network."""
        layout_dict = {}
        net_param_dict = self._network.parameters_dict()
        net_param_items = list(net_param_dict.items())
        for rank_id, param_stra_info in layout.items():
            local_param_dict = {}
            for param_name, stra_info in param_stra_info.items():
                for name, param in net_param_items:
                    if param_name.endswith(name):
                        param_info = {
                            "param_shape": param.shape,
                            "param_dtype": param.dtype,
                            "dev_matrix": stra_info.dev_matrix,
                            "tensor_map": stra_info.tensor_map,
                            "tensor_shape": stra_info.tensor_shape,
                            "field": stra_info.field,
                            "opt_weight_shard_step": stra_info.opt_weight_shard_step,
                            "opt_weight_shard_size": stra_info.opt_weight_shard_size,
                            "stage_id": stra_info.stage_id,
                            "pipeline_stages": stra_info.pipeline_stages,
                            "rank_list": stra_info.rank_list
                        }
                        local_param_dict[param_name] = param_info
                        break
            layout_dict[rank_id] = local_param_dict
        for rank_id_, param_stra_info_ in layout_dict.items():
            logger.debug("rank_id = %s", rank_id_)
            for param_name_, stra_info_ in param_stra_info_.items():
                logger.debug("param_name = %s, stra_info = %s", param_name_, stra_info_)
            logger.debug("\n")
        return layout_dict

    def _layout_process(self, stra_layout):
        """
        Return the layout list, stra_layout is one of params_info of cur_rank.
        """
        new_dev_mat, counter, new_tensor_map, full_opt_shard = self._get_dev_mat_for_opt_shard(
            stra_layout["opt_weight_shard_size"], stra_layout["dev_matrix"], stra_layout["tensor_map"])
        alphabet = 'abcdefghijklmnopqrstuvwxyz'
        alias_name = [alphabet[i] for i in range(len(new_dev_mat))]
        if stra_layout["opt_weight_shard_size"] == 0:
            new_tensor_map = tuple(tuple(alias_name[len(alias_name) - idx - 1] if idx != -1 else "None" for idx in sub)
                                   for sub in new_tensor_map)
        else:
            info = SimpleNamespace(
                new_dev_mat=new_dev_mat,
                new_tensor_map=new_tensor_map,
                full_opt_shard=full_opt_shard,
                counter=counter,
                alias_name=alias_name
            )
            new_tensor_map = self._get_tensor_map_for_opt_shard(info)
        new_tensor_map = self._compact_tensor_map(new_tensor_map)
        new_dev_mat = tuple(new_dev_mat)
        alias_name = tuple(alias_name)
        layout = Layout(new_dev_mat, alias_name, stra_layout["rank_list"])
        final_layout = layout(*new_tensor_map)
        logger.debug("The final layout is %s", final_layout.to_dict())
        cur_param_list = [final_layout, stra_layout["param_dtype"], stra_layout["param_shape"]]
        return cur_param_list

    def _get_dev_mat_for_opt_shard(self, opt_shard, dev_mat, tensor_map):
        """generate device matrix for opt shard scenario"""
        if opt_shard == 0:
            return dev_mat, -1, tensor_map, True
        used_dev_num = self._calc_used_dev_num(dev_mat, tensor_map)
        total_dev_num = int(np.prod(np.array(dev_mat)))
        if opt_shard == -1 or used_dev_num * opt_shard == total_dev_num:
            return dev_mat, -1, tensor_map, True
        remain_dev_num = total_dev_num // (used_dev_num * opt_shard)
        used_dev_mat_mask = self._get_used_dev_mat(dev_mat, tensor_map)
        info = SimpleNamespace(
            dev_mat=dev_mat,
            tensor_map=tensor_map,
            counter=-1,
            real_remain_dev_num=1,
            remain_dev_num=remain_dev_num
        )
        for axis, value in enumerate(dev_mat):
            if used_dev_mat_mask[axis]:
                continue
            info.counter = axis
            if info.real_remain_dev_num == info.remain_dev_num:
                return dev_mat, axis, tensor_map, False
            if info.real_remain_dev_num < info.remain_dev_num:
                info.real_remain_dev_num *= value
                continue
            # info.real_remain_dev_num > info.remain_dev_num，split axis.
            return self._split_dev_dim(info)
        if info.real_remain_dev_num == info.remain_dev_num:
            return dev_mat, info.counter, tensor_map, False
        return self._split_dev_dim(info)

    def _get_tensor_map_for_opt_shard(self, info: SimpleNamespace):
        """generate tensor map for opt shard scenario"""

        def idx_to_alias(idx):
            return "None" if idx == -1 else info.alias_name[len(info.alias_name) - idx - 1]

        def entry_to_alias(entry):
            if isinstance(entry, (list, tuple)):
                return tuple(idx_to_alias(i) for i in entry)
            return idx_to_alias(entry)

        used_dev_mat = self._get_used_dev_mat(info.new_dev_mat, info.new_tensor_map)
        if info.full_opt_shard:
            unused_idx = [len(used_dev_mat) - i - 1 for i, used in enumerate(used_dev_mat) if not used]
        else:
            unused_idx = [len(used_dev_mat) - i - 1 for i, used in enumerate(used_dev_mat) if
                          not used and i > info.counter]
        first_entry = info.new_tensor_map[0]
        first_list = list(first_entry) if isinstance(first_entry, (list, tuple)) else [first_entry]
        new_first_list = [dim for dim in first_list + unused_idx if dim != -1]
        first_alias_list = [idx_to_alias(i) for i in new_first_list] or ["None"]
        first_alias = first_alias_list[0] if len(first_alias_list) == 1 else tuple(first_alias_list)
        rest_alias = [entry_to_alias(entry) for entry in info.new_tensor_map[1:]]
        new_tensor_map = tuple([first_alias] + rest_alias)
        return new_tensor_map

    def _split_dev_dim(self, info: SimpleNamespace):
        """Split the counter dimension of dev_mat and adjust tensor_map."""
        dev_mat = info.dev_mat
        counter = info.counter
        splitted_dev_value = dev_mat[counter]
        new_dev_mat_value_first = info.remain_dev_num // (info.real_remain_dev_num // splitted_dev_value)
        new_dev_mat_value_second = splitted_dev_value // new_dev_mat_value_first
        new_dev_mat = dev_mat[:counter] + [new_dev_mat_value_first, new_dev_mat_value_second] + dev_mat[counter + 1:]
        flag = len(new_dev_mat) - 1 - counter
        new_tensor_map = [[v if v < flag or v == -1 else v + 1 for v in sub] for sub in info.tensor_map]
        return new_dev_mat, counter, new_tensor_map, False

    def _calc_used_dev_num(self, dev_mat, tensor_map):
        """Count the total number of device nums that have been used."""
        idx_flat = [idx for idx in chain.from_iterable(tensor_map) if idx != -1]
        if not idx_flat:
            return 1
        prod_list = [dev_mat[len(dev_mat) - idx - 1] for idx in idx_flat]
        return int(np.prod(prod_list))

    def _get_used_dev_mat(self, dev_mat, tensor_map) -> List[bool]:
        """List that records whether the device ID is being used or not."""
        used = set()
        for elem in tensor_map:
            if isinstance(elem, (list, tuple)):
                used.update(i for i in elem if i != -1)
            elif elem != -1:
                used.add(elem)
        return [(len(dev_mat) - i - 1) in used for i in range(len(dev_mat))]

    def _compact_tensor_map(self, alias_map: Sequence[StrOrTuple]) -> Tuple[StrOrTuple, ...]:
        """Extend tensor map of 'None'."""

        def _compress(elem: StrOrTuple) -> StrOrTuple:
            if isinstance(elem, (list, tuple)):
                compressed = tuple(_compress(e) for e in elem)
                if all(x == 'None' for x in compressed):
                    return 'None'
                return compressed
            return elem

        return tuple(_compress(e) for e in alias_map)

    def _layout_to_string(self, layout_info):
        """Print layout info."""
        for rank_id, param_layout in layout_info.items():
            logger.debug("rank_id=%s", rank_id)
            for param_name, cur_param_list in param_layout.items():
                final_layout, param_type, param_shape = cur_param_list
                logger.debug("param_name=%s: [param_layout=%s, param_type=%s, param_shape=%s]",
                             param_name, final_layout.to_dict(), param_type, param_shape)
            logger.debug("\n")

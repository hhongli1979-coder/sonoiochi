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
"""Cell of auto parallel"""
from __future__ import absolute_import
from __future__ import division

import numpy as np

import mindspore.log as logger
from mindspore import context
from mindspore.nn.cell import Cell
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.ops.operations.comm_ops import AllGather
from mindspore.communication import GlobalComm, get_rank
from mindspore.common import jit
from mindspore.common import dtype as msdtype
from mindspore.parallel.shard import Layout
from mindspore.communication import create_group, destroy_group
from mindspore.communication._comm_helper import _get_group_map
from mindspore.train._utils import get_parameter_redundancy, remove_param_redundancy
from mindspore.communication.management import get_group_size

_ALLGATHER_CELL = None


class AllGatherCell(Cell):
    """
    Allgather cell, used in model parallel scenario.
    To allgather the selected parameter slice from each device.
    """

    def __init__(self, group, do_reshape, after_reshape_slice_shape):
        super(AllGatherCell, self).__init__(auto_prefix=False)
        self.allgather = AllGather(group)
        self.do_reshape = do_reshape
        self.after_reshape_slice_shape = tuple(after_reshape_slice_shape)
        self.add_flags(skip_auto_parallel_compile=True)

    @jit()
    def construct(self, x):
        if self.do_reshape:
            x = P.Reshape()(x, self.after_reshape_slice_shape)
        x = self.allgather(x)
        return x


class SaveOptShardCkptCell(Cell):
    """
    Allgather cell, used in optimizer parallel scenario.
    Firstly gather the tensor to original layout in the specified device group.
    Then gather the whole parameter slices from all devices.

    Note:
        This could be optimized later with less communication consumption.
    """

    def __init__(self, group, do_reshape, after_reshape_slice_shape):
        super(SaveOptShardCkptCell, self).__init__(auto_prefix=False)
        self.allgather1 = AllGather(group)
        self.allgather2 = AllGather()
        self.do_reshape = do_reshape
        self.after_reshape_slice_shape = tuple(after_reshape_slice_shape)
        self.add_flags(skip_auto_parallel_compile=True)

    def construct(self, x):
        x = self.allgather1(x)
        if self.do_reshape:
            x = P.Reshape()(x, self.after_reshape_slice_shape)
        x = self.allgather2(x)

        return x


class SingleCommunicator(Cell):
    """
    Used to broadcast single parameter.
    """

    def __init__(self, group_name):
        super(SingleCommunicator, self).__init__()
        self.allreduce = P.AllReduce(group=group_name)
        self.add_flags(skip_auto_parallel_compile=True)

    def construct(self, loaded_param):
        result = self.allreduce(loaded_param)
        return result


def get_allgather_cell(group, need_merge_twice=False, do_reshape=False, after_reshape_slice_shape=()):
    """Get AllGatherCell object."""
    global _ALLGATHER_CELL
    if need_merge_twice:
        _ALLGATHER_CELL = SaveOptShardCkptCell(group, do_reshape, after_reshape_slice_shape)
    else:
        if group:
            _ALLGATHER_CELL = AllGatherCell(group, do_reshape, after_reshape_slice_shape)
        else:
            _ALLGATHER_CELL = AllGatherCell(GlobalComm.WORLD_COMM_GROUP, do_reshape, after_reshape_slice_shape)
    return _ALLGATHER_CELL


def destroy_allgather_cell():
    """Destroy AllGatherCell object."""
    global _ALLGATHER_CELL
    if _ALLGATHER_CELL:
        _ALLGATHER_CELL = None


def _chang_parallel_context(origin_dataset_strategy):
    """Change the original parallel state."""
    if context.get_context("mode") == context.GRAPH_MODE:
        context.set_auto_parallel_context(parallel_mode="hybrid_parallel")
        if origin_dataset_strategy != "data_parallel":
            context.set_auto_parallel_context(dataset_strategy="data_parallel")


def _restore_parallel_context(origin_parallel_mode, origin_dataset_strategy):
    """Restore the original parallel state."""
    if context.get_context("mode") == context.GRAPH_MODE:
        context.set_auto_parallel_context(parallel_mode=origin_parallel_mode)
        if origin_dataset_strategy != "data_parallel":
            if origin_dataset_strategy is not None and isinstance(origin_dataset_strategy, list):
                origin_dataset_strategy = tuple(tuple(ds_item) for ds_item in origin_dataset_strategy)
            context.set_auto_parallel_context(dataset_strategy=origin_dataset_strategy)


def _get_group_name(group_map, group):
    """get group name"""
    group_name = str(group)
    is_manual_communication_group = True
    if group_map:
        for name, rank_list in group_map.items():
            if list(group) == rank_list:
                group_name = name
                is_manual_communication_group = False
                break
    if is_manual_communication_group:
        create_group(str(group), list(group))
    return group_name, is_manual_communication_group


def _single_parameter_broadcast(net, layout, cur_rank=0, initial_rank=0):
    """
    Broadcast single parameter to other rank in data parallel dimension.
    """
    from mindspore import Tensor
    origin_parallel_mode = context.get_auto_parallel_context("parallel_mode")
    origin_dataset_strategy = context.get_auto_parallel_context("dataset_strategy")
    if layout:
        param_redundancy = get_parameter_redundancy(layout, initial_rank)
    else:
        param_redundancy = get_parameter_redundancy(net)
    if not param_redundancy:
        return
    single_params = remove_param_redundancy(param_redundancy)
    if not single_params:
        return
    param_redundancy_reversed = {}
    for key, redundancy in param_redundancy.items():
        for item in redundancy:
            if len(item) == 1:
                continue
            if cur_rank in item:
                param_redundancy_reversed.setdefault(item, []).append(key)
    if not param_redundancy_reversed or cur_rank not in single_params:
        return
    net_param_dict = net.parameters_dict()
    _chang_parallel_context(origin_dataset_strategy)
    group_map = _get_group_map()
    for group, params in param_redundancy_reversed.items():
        group_name, is_manual_communication_group = _get_group_name(group_map, group)
        allreduce_input = []
        for param in params:
            if param not in net_param_dict:
                continue
            real_param = net_param_dict[param]
            if param not in single_params[cur_rank]:
                real_param.set_data(Tensor(np.zeros(real_param.shape), dtype=real_param.dtype), real_param.sliced)
            allreduce_input.append(real_param)
        if not allreduce_input:
            continue
        communicator = SingleCommunicator(group_name)
        for real_param in allreduce_input:
            real_param.set_data(communicator(real_param), real_param.sliced)
        if is_manual_communication_group:
            destroy_group(group_name)
    _restore_parallel_context(origin_parallel_mode, origin_dataset_strategy)


def _get_tensor_map_for_opt_shard(dev_mat, tensor_map, full_opt_shard, counter, alias_name):
    used_dev_mat = _get_used_dev_mat(dev_mat, tensor_map)
    if full_opt_shard:
        unused_idx = [len(used_dev_mat) - i - 1 for i in range(len(used_dev_mat)) if not used_dev_mat[i]]
    else:
        unused_idx = []
        real_idx = 0
        for i in range(len(used_dev_mat)):
            if used_dev_mat[i]:
                continue
            if real_idx > counter:
                unused_idx.append(len(used_dev_mat) - i - 1)
            if not used_dev_mat[i]:
                real_idx += 1

    opt_shard_dim = unused_idx
    if tensor_map[0] != -1:
        opt_shard_dim = [tensor_map[0]] + opt_shard_dim
    opt_shard_name = tuple([alias_name[len(alias_name) - i - 1] if i != -1 else "None" for i in opt_shard_dim])
    og_name = [alias_name[len(alias_name) - i - 1] if i != -1 else "None" for i in tensor_map[1:]]
    new_tensor_map = tuple([opt_shard_name] + og_name)
    return new_tensor_map


def _get_used_dev_mat(dev_mat, tensormap):
    used_dev_mat = []
    for i in range(len(dev_mat)):
        idx = len(dev_mat) - i - 1
        if idx in tensormap:
            used_dev_mat.append(True)
        else:
            used_dev_mat.append(False)
    return used_dev_mat


def _get_dev_mat_for_opt_shard(opt_shard, dev_mat, tensor_map):
    if opt_shard == 0:
        return dev_mat, -1, tensor_map, True
    used_dev_num = int(np.prod(np.array([dev_mat[len(dev_mat) - i - 1] if i != -1 else 1 for i in tensor_map])))
    total_dev_num = int(np.prod(np.array(dev_mat)))
    if opt_shard == -1 or used_dev_num * opt_shard == total_dev_num:
        # 饱和切分不需要调整dev mat
        return dev_mat, -1, tensor_map, True
    # 非饱和根据场景调整dev mat
    remain_dev_num = total_dev_num // (used_dev_num * opt_shard)
    real_remain_dev_num = 1
    used_dev_mat_mask = _get_used_dev_mat(dev_mat, tensor_map)
    counter = -1
    for i, value in enumerate(dev_mat):
        if used_dev_mat_mask[i]:
            # 当前维度已经被使用，不被计算在有优化器并行中
            continue
        if real_remain_dev_num == remain_dev_num:
            # 现有dev mat已经满足需求，不需要调整
            # 通过counter值修改tensor map
            return dev_mat, counter, tensor_map, False
        elif real_remain_dev_num < remain_dev_num:
            real_remain_dev_num *= value
        else:
            # 对counter位置的维度进行拆分
            splitted_dev_value = dev_mat[counter]
            new_dev_mat_value_first = remain_dev_num // (real_remain_dev_num // splitted_dev_value)
            new_dev_mat_value_second = splitted_dev_value // new_dev_mat_value_first
            new_dev_mat = dev_mat[:counter] + [new_dev_mat_value_first, new_dev_mat_value_second] + dev_mat[
                                                                                                    counter + 1:]
            new_tensor_map = [value if value < len(dev_mat) - counter - 1 else value + 1 for value in tensor_map]
            return new_dev_mat, counter, new_tensor_map, False
        counter += 1
    if real_remain_dev_num == remain_dev_num:
        # 现有dev mat已经满足需求，不需要调整
        # 通过counter值修改tensor map
        return dev_mat, counter, tensor_map, False
    else:
        # 对counter位置的维度进行拆分
        splitted_dev_value = dev_mat[counter]
        new_dev_mat_value_first = remain_dev_num // (real_remain_dev_num // splitted_dev_value)
        new_dev_mat_value_second = splitted_dev_value // new_dev_mat_value_first
        new_dev_mat = dev_mat[:counter] + [new_dev_mat_value_first, new_dev_mat_value_second] + dev_mat[
                                                                                                counter + 1:]
        new_tensor_map = [value if value < len(dev_mat) - counter - 1 else value + 1 for value in tensor_map]
        return new_dev_mat, counter, new_tensor_map, False


def _layout_process(input_stra_layout_list):
    """return the layout list."""
    output_layout_list = []
    alphabet = 'abcdefghijklmnopqrstuvwxyz'
    for i, stra_layout in enumerate(input_stra_layout_list):
        opt_shard = stra_layout[5]
        dev_mat = stra_layout[0]
        tensor_map = stra_layout[1]
        new_dev_mat, counter, new_tensor_map, full_opt_shard = _get_dev_mat_for_opt_shard(opt_shard, dev_mat,
                                                                                          tensor_map)
        alias_name = [alphabet[i] for i in range(len(new_dev_mat))]
        if opt_shard != 0:
            # 开了优化器并行，需要修改new_tensor_map
            new_tensor_map = _get_tensor_map_for_opt_shard(new_dev_mat, new_tensor_map, full_opt_shard, counter,
                                                           alias_name)
        else:
            new_tensor_map = tuple([alias_name[len(alias_name) - i - 1] if i != -1 else "None" for i in new_tensor_map])
        all_dev_num = get_group_size()
        local_dev_num = int(np.prod(np.array(new_dev_mat)))
        if all_dev_num != local_dev_num:
            # 其中一个网络开启了pp，导致实际设备数和计算出的设备数不一致
            remain = all_dev_num // local_dev_num
            new_dev_mat.insert(0, remain)
            alias_name.insert(0, 'pp_remain_dev')
        new_dev_mat = tuple(new_dev_mat)
        alias_name = tuple(alias_name)
        layout = Layout(new_dev_mat, alias_name)
        final_layout = layout(*new_tensor_map)
        logger.debug("The final layout is ", final_layout.to_dict())
        output_layout_list.append(final_layout)
    return output_layout_list


def _ops_process(input_layout_list, ops_type):
    """return the ops list, which contains the assign or identity ops."""
    output_ops_list = []
    for final_layout in input_layout_list:
        if ops_type == "assign":
            ops = P.Assign().shard(in_strategy=(final_layout, final_layout), out_strategy=(final_layout,))
        elif ops_type == "identity":
            ops = P.Identity().shard(in_strategy=(final_layout,), out_strategy=(final_layout,))
        else:
            raise ValueError("The ops_type should be assign or identity.")
        ops.add_prim_attr("self_define_shard", True)
        output_ops_list.append(ops)
    return output_ops_list


class _AllReduceCell(Cell):
    def __init__(self, src_param_info_list):
        super().__init__()
        self.allreduce_list = []
        self.param_list = []
        self.has_data_in_current_stage_list = []
        self.param_shape = []
        self.zeros = P.Zeros()
        for param_info in src_param_info_list:
            if param_info.need_all_reduce:
                self.has_data_in_current_stage_list.append(param_info.has_data_in_current_stage)
                self.allreduce_list.append(param_info.get_all_reduce_op())
                self.param_list.append(param_info.get_param_data())
                og_shape = param_info.get_param_data().shape
                if param_info.has_data_in_current_stage:
                    self.param_shape.append(og_shape)
                else:
                    stra = param_info.get_param_strategy()
                    self.param_shape.append(tuple([og_shape[i] // stra[i] for i in range(len(stra))]))

    def construct(self):
        output_param_list = []
        for i in range(len(self.allreduce_list)):
            if self.has_data_in_current_stage_list[i]:
                all_reduce_value = self.param_list[i]
                output_param_list.append(self.allreduce_list[i](all_reduce_value))
            else:
                all_reduce_value = self.zeros(self.param_shape[i], msdtype.float32)
                src_param = self.allreduce_list[i](all_reduce_value)
                output_param_list.append(src_param)
        return output_param_list


class _ParameterInfo:
    def __init__(self, param_name, param_data, src_stra_info, dst_stra_info, from_pp_stages, to_pp_stages):
        self._from_dev_num_in_stage = get_group_size() // from_pp_stages
        to_dev_num_in_stage = get_group_size() // to_pp_stages
        self._current_rank_id = get_rank()
        self._param_name = param_name
        self._param_data = param_data
        from_stage_id = src_stra_info[6][0]
        to_stage_id = dst_stra_info[6][0]
        self._src_stra_info = src_stra_info
        self._dst_stra_info = dst_stra_info
        self._from_rank_id = list(
            range(self._from_dev_num_in_stage * from_stage_id, self._from_dev_num_in_stage * (from_stage_id + 1)))
        self._to_rank_id = list(range(to_dev_num_in_stage * to_stage_id, to_dev_num_in_stage * (to_stage_id + 1)))
        self._need_transform = False
        self._need_all_reduce = False
        self._all_reduce_group = None
        self._strategy = None
        self._has_data_in_current_stage = self._current_rank_id in self._from_rank_id
        self._has_data_in_current_stage_dst = self._current_rank_id in self._to_rank_id
        self._diff_rank_id = [rank_id for rank_id in self._to_rank_id if rank_id not in self._from_rank_id]
        if self._has_data_in_current_stage or self._current_rank_id in self._diff_rank_id:
            if self._current_rank_id in self._to_rank_id:
                self._need_transform = True
            self._create_all_reduce_group()
        logger.debug(f"Parameter info is {self.to_dict()}")

    def get_all_reduce_op(self):
        return P.AllReduce(group=self._all_reduce_group)

    def get_param_data(self):
        return self._param_data

    def get_param_strategy(self):
        if self._strategy is None:
            dev_mat = self._src_stra_info[0]
            tensor_map = self._src_stra_info[1]
            self._strategy = [dev_mat[len(dev_mat) - i - 1] if i != -1 else 1 for i in tensor_map]
            opt_shard = self._src_stra_info[5]
            if opt_shard != 0:
                if opt_shard != -1:
                    self._strategy[0] = self._strategy[0] * opt_shard
                else:
                    remain_dev_mat = [dev_mat[dev_mat_idx] for dev_mat_idx in dev_mat if len(dev_mat) - dev_mat_idx - 1]
                    remain_prod_dev = np.prod(np.array(remain_dev_mat))
                    self._strategy[0] = self._strategy[0] * remain_prod_dev
        return tuple(self._strategy)

    def to_dict(self):
        return {"param_name": self._param_name, "need_transform": self._need_transform,
                "need_all_reduce": self._need_all_reduce,
                "diff_rank_id": self._diff_rank_id}

    @property
    def need_transform(self):
        return self._need_transform

    @property
    def need_all_reduce(self):
        return self._need_all_reduce

    @property
    def param_name(self):
        return self._param_name

    @property
    def has_data_in_current_stage(self):
        return self._has_data_in_current_stage

    @property
    def has_data_in_current_stage_dst(self):
        return self._has_data_in_current_stage_dst

    @property
    def src_stra_info(self):
        return self._src_stra_info

    @property
    def dst_stra_info(self):
        return self._dst_stra_info

    def _create_all_reduce_group(self):
        if len(self._to_rank_id) > len(self._from_rank_id):
            self._need_all_reduce = True
            current_rank_stage_id = self._current_rank_id // self._from_dev_num_in_stage
            rank_pos_in_stage = [rank_id for rank_id in range(self._from_dev_num_in_stage * current_rank_stage_id,
                                                              self._from_dev_num_in_stage * (
                                                                      current_rank_stage_id + 1))].index(
                self._current_rank_id)
            all_reduce_rank_list = [self._from_rank_id[rank_pos_in_stage]]
            while rank_pos_in_stage < len(self._diff_rank_id):
                all_reduce_rank_list.append(self._diff_rank_id[rank_pos_in_stage])
                rank_pos_in_stage += self._from_dev_num_in_stage
            all_reduce_rank_list.sort()
            logger.debug(f"For param {self._param_name}, its group is {all_reduce_rank_list}.")
            str_rank_list = '-'.join([str(rank) for rank in all_reduce_rank_list])
            self._all_reduce_group = f"{self._param_name}_group-{str_rank_list}"
            create_group(self._all_reduce_group, all_reduce_rank_list)


class _ReshardParameters(Cell):
    """reshard parameter class"""

    def __init__(self, src_param_name_intersection, dst_param_name_intersection):
        super().__init__()
        src_stra_layout_list = []
        self.src_net_param_list = []
        dst_stra_layout_list = []
        self.dst_net_param_list = []
        for i, src_param_info in enumerate(src_param_name_intersection):
            src_param_name = src_param_info.param_name
            src_layout = src_param_info.src_stra_info
            if src_layout is None:
                raise ValueError(f"Can not find the layout for {src_param_name} in src_network.")
            src_stra_layout_list.append(src_layout)
            self.src_net_param_list.append(src_param_info.get_param_data())
            dst_param_info = dst_param_name_intersection[i]
            dst_param_name = dst_param_info.param_name
            dst_layout = dst_param_info.dst_stra_info
            if dst_layout is None:
                raise ValueError(f"Can not find the layout for {dst_param_name} in dst_network.")
            dst_stra_layout_list.append(dst_layout)
            self.dst_net_param_list.append(dst_param_info.get_param_data())

        from_layout_list = _layout_process(src_stra_layout_list)
        to_layout_list = _layout_process(dst_stra_layout_list)
        self.from_identity_list = _ops_process(from_layout_list, "identity")
        self.to_identity_list = _ops_process(to_layout_list, "identity")
        self.to_assign_list = _ops_process(to_layout_list, "assign")

    def construct(self, *param_list):
        bool_value = True
        for i in range(len(self.from_identity_list)):
            src_param_identity = self.from_identity_list[i](self.src_net_param_list[i])
            src_param_identity = self.to_identity_list[i](src_param_identity)
            bool_value = F.depend(bool_value, self.to_assign_list[i](self.dst_net_param_list[i], src_param_identity))
        return bool_value


class _ReshardParametersPP(Cell):
    """reshard parameter class"""

    def __init__(self, src_param_name_intersection, dst_param_name_intersection):
        super().__init__()

        src_stra_layout_list = []
        self.src_net_param_list = []
        dst_stra_layout_list = []
        self.dst_net_param_list = []
        self.virtual_dataset_layout_flag = []
        for i, src_param_info in enumerate(src_param_name_intersection):
            # 当前卡上的数据只有在dst的rank中有时，才需要倒换
            # 也有可能是当前卡并不需要倒换，但是需要allreduce
            if src_param_info.need_transform or src_param_info.need_all_reduce:
                src_param_name = src_param_info.param_name
                src_layout = src_param_info.src_stra_info
                if src_layout is None:
                    raise ValueError(f"Can not find the layout for {src_param_name} in src_network.")
                src_stra_layout_list.append(src_layout)
                self.src_net_param_list.append(src_param_info.get_param_data())
                # 如果param在当前stage没有数据，则需要通过allreduce获取数据。
                if not src_param_info.has_data_in_current_stage:
                    self.virtual_dataset_layout_flag.append(True)
                else:
                    self.virtual_dataset_layout_flag.append(False)
            dst_param_info = dst_param_name_intersection[i]
            dst_param_name = dst_param_info.param_name
            dst_layout = dst_param_info.dst_stra_info
            if dst_layout is None:
                raise ValueError(f"Can not find the layout for {dst_param_name} in dst_network.")
            if dst_param_info.has_data_in_current_stage_dst:
                dst_stra_layout_list.append(dst_layout)
                self.dst_net_param_list.append(dst_param_info.get_param_data())

        from_layout_list = _layout_process(src_stra_layout_list)
        to_layout_list = _layout_process(dst_stra_layout_list)
        self.from_identity_list = _ops_process(from_layout_list, "identity")
        self.from_assign_list = _ops_process(from_layout_list, "assign")
        self.to_identity_list = _ops_process(to_layout_list, "identity")
        self.to_assign_list = _ops_process(to_layout_list, "assign")
        self.dataset_layout = tuple([from_layout_list[i] for i in range(len(from_layout_list))])

    def construct(self, *param_list):
        bool_value = True
        for i in range(len(self.from_identity_list)):
            src_param_identity = self.to_identity_list[i](param_list[i])
            bool_value = F.depend(bool_value, self.to_assign_list[i](self.dst_net_param_list[i], src_param_identity))
        return bool_value

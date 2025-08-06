from abc import ABC

import numpy as np

from mindspore import nn, ops, Tensor
from typing import Any, Optional

from mindspore.python.mindspore.communication.management import get_group_size


class _RecvInfoMeta(ABC):
    def __init__(self, recv_dtype, recv_shape):
        self._recv_dtype = recv_dtype
        self._recv_shape = recv_shape

    @property
    def recv_shape(self):
        return self._recv_shape

    @property
    def recv_dtype(self):
        return self._recv_dtype


class _RecvInfo(ABC):
    def __init__(self, input_name: str, source_stage: int, buffer: Tensor, position_id: int = -1):
        self.input_name = input_name
        self._source_stage = source_stage
        self._buffer = buffer
        self._position_id = position_id
    @property
    def source_stage(self):
        return self._source_stage

    @property
    def buffer(self):
        return self._buffer

    @buffer.setter
    def buffer(self, val):
        self._buffer = val

    @property
    def position_id(self):
        return self._position_id

    @position_id.setter
    def position_id(self, val):
        self._position_id = val

    def __repr__(self):
        return f"RecvInfo: input_name is {self.input_name}, source_stage is {self._source_stage}"


class PipelineStage(ABC):
    def __init__(self,
                 submodule: nn.Cell,
                 stage_index: int,
                 stage_num: int,
                 chunk_num: int,
                 layout=None,
                 shared_param=None,
                 is_v_shape=False,
                 has_backward=True,
                 stage_input_info=None,
                 stage_output_info=None,
                 dw_builder=None):
        super().__init__()
        self.submodule = submodule
        self.stage_index = stage_index
        self.stage_num = stage_num
        self.layout = layout
        self.dw_funcs = dw_builder
        self.chunk_num = chunk_num
        self.is_v_shape = is_v_shape
        self.shared_parameter = shared_param
        self._has_backward = has_backward
        self._stage_input_info = stage_input_info
        self._stage_output_info = stage_output_info
        self._backward_func = None
        self._construct_backward_func()

        #forward information cache
        self.args_recv_info: dict[int, tuple[_RecvInfo, ...]] = {}
        self.act_send_info : dict[int, int] = {}

        #backward information cache
        self.grad_recv_info: dict = {}
        self.grad_send_info: dict = {}

        # record recv ops
        self.args_recv_ops_dict: dict[int, list[ops.Receive]] = {}
        self.grad_recv_ops_dict: dict[int, list[ops.Receive]] = {}
        # param check
        self._infer_group_list()
        if self.group_list is None:
            raise ValueError("group_list cannot be None")

    @property
    def is_first_stage(self):
        return self.stage_index == 0

    @property
    def is_last_stage(self):
        return self.stage_index == self.stage_num - 1

    @property
    def has_backward(self):
        return self._has_backward

    @property
    def stage_input_info(self):
        return self._stage_input_info

    @property
    def stage_output_info(self):
        return self._stage_output_info


    def _infer_group_list(self):
        device_nums = get_group_size("hccl_world_group")
        rank = get_rank()
        per_stage_device_nums = device_nums // self.stage_num
        local_stage_rank_id = rank %per_stage_device_nums
        group = range(0, self.stage_num)
        self.group_list = [local_stage_rank_id + x * per_stage_device_nums for x in group]
    def get_prev_rank(self):
        if self.stage_num == 0:
            raise ValueError("stage_num cannot be zero")
        return self.group_list[(self.stage_index - 1) % self.stage_num]

    def get_next_rank(self):
        if self.stage_num == 0:
            raise ValueError("stage_num cannot be zero")
        return self.group_list[(self.stage_index + 1) % self.stage_num]

    def check_inputs(self):
        pass

    def _construct_backward_func(self):
        self._backward_func = ops.GradOperation(get_all=True, get_by_list=True, sens_param=True)(
            self.submodule, self.submodule.trainable_params())

    def reorder_fwd_input_args(self, mbs_index, origin_input_args, recv_args):
        if recv_args is None:
            return origin_input_args
        reorder_args_list = []
        max_position_id = -1
        recv_arg_cnt = 0
        args_size = len(origin_input_args) + len(recv_args)
        recv_info = self.args_recv_info[mbs_index]
        for idx, cur_recv_args in enumerate(recv_args):
            recv_info = self.args_recv_info[mbs_index]
            cur_position_id = recv_info[idx].position_id
            if cur_position_id == -1:
                recv_info[idx].position_id = recv_arg_cnt + len(origin_input_args)
                recv_arg_cnt += 1
            max_position_id = max(max_position_id, cur_position_id)
            if max_position_id >= args_size:
                raise ValueError(f"position_id cannot be larger than args_size, but got {max_position_id}")


        origin_input_args_idx = 0
        recv_args_idx = 0
        final_input_args_idx = 0
        final_input_args = []

        while recv_args_idx < len(recv_args) and origin_input_args_idx < len(origin_input_args):
            if recv_info[recv_args_idx].position_id == final_input_args_idx:
                final_input_args.append(recv_args[recv_args_idx])
                recv_args_idx += 1
            else:
                final_input_args.append(origin_input_args[origin_input_args_idx])
                origin_input_args_idx += 1
            final_input_args_idx += 1

        while origin_input_args_idx < len(origin_input_args):
            final_input_args.append(origin_input_args[origin_input_args_idx])
            origin_input_args_idx += 1

        while recv_args_idx < len(recv_args):
            final_input_args.append(recv_args[recv_args_idx])
            recv_args_idx += 1

        return final_input_args


    def perform_backward(self):
        pass


    def _get_recv_activation(self, mbs_index):
        recv_infos = self.args_recv_info[mbs_index]
        recv_ops = self.args_recv_ops_dict[mbs_index]
        recv_act_list = []
        for idx, recv_info in enumerate(recv_infos):
            recv_op = recv_ops[idx]
            recv_act = recv_op(recv_info.buffer)
            recv_act_list.append(recv_act)
        return recv_act_list

    def perform_forward(self, input_args, input_kwargs: Optional[dict[str, Any]] = None):
        output = self.submodule(*input_args, **input_kwargs)
        output = output if isinstance(output, tuple) else (output, )
        return output

    def backward_weights(self):
        pass

    def backward_inputs(self):
        pass

    def _prepare_forward_infra(self, microbatches_num):
        for mbs_index in range(microbatches_num):
            recv_infos = []
            for stage_info in self._stage_input_info:
                recv_info = _RecvInfo(f"recv_for_{self.stage_index}_from_{self.stage_index-1}",
                                      self.stage_index - 1,
                                      Tensor(np.zeros(stage_info.recv_shape), dtype=stage_info.recv_dtype))
                recv_infos.append(recv_info)
            self.args_recv_info[mbs_index] = tuple(recv_infos)

        #init act send info
        for idx in range(len(self._stage_output_info)):
            if not self.is_last_stage:
                self.act_send_info[idx] = self.stage_index + 1
            else:
                self.act_send_info[idx] = None

    def _prepare_backward_infra(self, microbatches_num):
        for mbs_index in range(microbatches_num):
            recv_infos = []
            for stage_info in self._stage_output_info:
                recv_info = _RecvInfo(f"recv_for_{self.stage_index}_from_{self.stage_index+1}",
                                      self.stage_index+1,
                                      Tensor(np.zeros(stage_info.recv_shape), dtype=stage_info.recv_dtype))
                recv_infos.append(recv_info)
            self.grad_recv_info[mbs_index] = tuple(recv_infos)

        # init grad send info
        for idx in range(len(self._stage_input_info)):
            if not self.is_first_stage:
                self.grad_send_info[idx] = self.stage_index - 1
            else:
                self.grad_send_info[idx] = None

    def _build_recv_ops(self, mbs_index, recv_infos):
        recv_ops: list[ops.Receive] = []
        for idx, recv_info in enumerate(recv_infos):
            source_global_rank = self.group_list[recv_info.source_stage]
            sr_tag = mbs_index * len(recv_infos) + idx
            recv_op = ops.Receive(sr_tag=sr_tag, src_rank=source_global_rank, shape=recv_info.buffer.shape,
                                  dtype=recv_info.buffer.dtype, group="hccl_world_group")
            recv_ops.append(recv_op)
        return recv_ops

    def get_fwd_recv_ops(self, mbs_index):
        if mbs_index < 0 or mbs_index >= len(self.args_recv_ops_dict.keys()):
            raise ValueError(f"invalid mbs_index: {mbs_index}")
        return self.args_recv_ops_dict[mbs_index]

    def get_bwd_recv_ops(self, mbs_index):
        if mbs_index < 0 or mbs_index >= len(self.grad_recv_ops_dict.keys()):
            raise ValueError(f"invalid mbs_index: {mbs_index}")
        return self.grad_recv_ops_dict[mbs_index]

    def build_all_fwd_recv_ops(self, microbatches_num):
        for mbs_index in range(microbatches_num):
            self.args_recv_ops_dict[mbs_index] = self.build_fwd_recv_ops(mbs_index)

    def build_all_bwd_recv_ops(self, microbatches_num):
        for mbs_index in range(microbatches_num):
            self.grad_recv_ops_dict[mbs_index] = self.build_bwd_recv_ops(mbs_index)

    def build_fwd_recv_ops(self, mbs_index):
        if self.is_first_stage:
            return [None]
        recv_infos = self.args_recv_info[mbs_index]
        return self._build_recv_ops(mbs_index, recv_infos)

    def build_bwd_recv_ops(self, mbs_index):
        if self.is_last_stage:
            return [None]
        recv_infos = self.grad_recv_info[mbs_index]
        return self._build_recv_ops(mbs_index, recv_infos)

    def exec_fwd_recv_ops(self, recv_ops: list[ops.Receive], mbs_index):
        recv_infos = self.args_recv_info[mbs_index]
        recv_out_list = []
        for idx, recv_info in enumerate(recv_infos):
            recv_op = recv_ops[idx]
            recv_out = recv_op(recv_info.buffer)
            recv_out_list.append(recv_out)
        return recv_out_list

    def exec_bwd_recv_ops(self, recv_ops: list[ops.Receive], mbs_index):
        recv_infos = self.grad_recv_info[mbs_index]
        recv_out_list = []
        for idx, recv_info in enumerate(recv_infos):
            recv_op = recv_ops[idx]
            recv_out = recv_op(recv_info.buffer)
            recv_out_list.append(recv_out)
        return recv_out_list

    def _build_send_ops(self, stage_info, send_info, mbs_index):
        send_ops: list[ops.Send] = []
        for idx in range(len(stage_info)):
            dst_stage = send_info[idx]
            dst_rank = self.group_list[dst_stage]
            sr_tag = mbs_index * len(stage_info) + idx
            send_op = ops.Send(sr_tag=sr_tag, dest_rank=dst_rank)
            send_ops.append(send_op)
        return send_ops

    def build_fwd_send_ops(self, mbs_index):
        return self._build_send_ops(self.stage_output_info, self.act_send_info, mbs_index)

    def build_bwd_send_ops(self, mbs_index):
        return self._build_send_ops(self.stage_input_info, self.grad_send_info, mbs_index)

    def exec_send_ops(self, send_ops, out_tuple):
        if len(send_ops) != len(out_tuple):
            raise ValueError("send_ops and out_tuple must have the same length.")
        send_out_list = []
        for idx, out in enumerate(out_tuple):
            send_out = send_ops[idx](out)
            send_out_list.append(send_out)
        return send_out_list


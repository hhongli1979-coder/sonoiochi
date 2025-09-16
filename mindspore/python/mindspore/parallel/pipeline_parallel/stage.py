import os
from abc import ABC, abstractmethod

import numpy as np
from mindspore import nn, ops, Tensor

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
    def __init__(self, input_name: str, source_stage: int, buffer: Tensor):
        self.input_name = input_name
        self._source_stage = source_stage
        self._buffer = buffer
    @property
    def source_stage(self):
        return self._source_stage

    @property
    def buffer(self):
        return self._buffer

    def __repr__(self):
        return f"RecvInfo: input_name is {self.input_name}, source_stage is {self._source_stage}"


class PipelineStage(ABC):
    def __init__(self,
                 submodule: nn.Cell,
                 stage_index: int,
                 stage_num: int,
                 chunk_num: int,
                 group_list=None,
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
        self.group_list = group_list
        self.dw_funcs = dw_builder
        self.chunk_num = chunk_num
        self.is_v_shape = is_v_shape
        self.shared_parameter = shared_param
        self._has_backward = has_backward
        self._stage_input_info = stage_input_info
        self._stage_output_info = stage_output_info
        self._backward_func = None
        self.construct_backward_func()

        #forward information cache
        self.args_recv_info: dict[int, tuple[_RecvInfo, ...]] = {}
        self.act_send_info : dict[int, int] = {}

        #backward information cache
        self.grad_recv_info: dict = {}
        self.grad_send_info: dict = {}

        # param check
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

    def construct_backward_func(self):
        self._backward_func = ops.GradOperation(get_all=True, get_by_list=True, sens_param=True)(
            self.submodule, self.submodule.trainable_params())

    @property
    def backward_func(self):
        return self._backward_func

    @property
    def forward_func(self):
        return self.submodule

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

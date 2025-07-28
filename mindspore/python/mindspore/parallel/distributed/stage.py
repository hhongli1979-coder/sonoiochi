import os
from abc import ABC, abstramemethod
from mindpsore import nn, ops

class RecvInfo(ABC):
    def __init__(self, recv_shape, recv_type):
        self._recv_shape = recv_shape
        self._recv_type = recv_type

    @property
    def recv_shape(self):
        return self._recv_shape

    @property
    def recv_type(self):
        return self._recv_type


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

        # 参数校验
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

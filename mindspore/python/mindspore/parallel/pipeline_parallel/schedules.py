from abc import ABC, abstractmethod
from enum import Enum, auto
from .utils import _MicroBatch


class MetaStepType(Enum):
    FORWARD = auto()
    BACKWARD = auto()
    FWD_RECV = auto()
    FWD_SEND = auto()
    BWD_RECV = auto()
    BWD_SEND = auto()


class MetaStep:
    __slots__ = ("type", "micro_index", "stage_index")

    def __init__(self, micro_index, type, stage_index):
        self.type = type
        self.micro_index = micro_index
        self.stage_index = stage_index

    def __str__(self):
        return f"MetaStep(type={self.type}, micro_index={self.micro_index}, stage_index={self.stage_index})"

    @staticmethod
    def from_str(step_str):
        pass


class _PipelineSchedule(ABC):
    def __init__(
        self,
        micro_batch_num,
        loss=None,
        args_batch_dim=None,
        kwargs_batch_dim=None,
        output_concat_dim=None,
        scale_grads=True
    ):
        self._micro_batch_num = micro_batch_num
        self._loss = loss
        self._args_batch_dim = args_batch_dim
        self._kwargs_batch_dim = kwargs_batch_dim
        self._output_concat_dim = output_concat_dim
        self._scale_grads = scale_grads
        self.split_micro_batch = _MicroBatch(self._micro_batch_num, self._args_batch_dim, self._kwargs_batch_dim)

    def split_microbatches(
        self,
        args,
        kwargs
    ):
        if args or kwargs:
            args_split, kwargs_split = self.split_micro_batch(args, kwargs)
            return args_split, kwargs_split
        return [()] * self._micro_batch_num, [{}] * self._micro_batch_num

    @abstractmethod
    def run_microbatches(
        self,
        arg_mbs,
        kwarg_mbs
    ):
        raise NotImplementedError

    @abstractmethod
    def run(
        self,
        *args,
        **kwargs
    ):
        raise NotImplementedError


class GPipe(_PipelineSchedule):
    def __init__(self,
        stage,
        micro_batch_num,
        loss=None,
        args_batch_dim=None,
        kwargs_batch_dim=None,
        output_concat_dim=None,
        scale_grads=True):
        super().__init__(
            micro_batch_num,
            loss=loss,
            args_batch_dim=args_batch_dim,
            kwargs_batch_dim=kwargs_batch_dim,
            output_concat_dim=output_concat_dim,
            scale_grads=scale_grads)
        self.stage = stage
        # dict[stage_index, list(MetaStep)]
        self.exec_order = {}
        _construct_pipeline_order()

    def _construct_pipeline_order(self):
        for stage in range(self.stage.stage_num):
            order_list = []
            for micro in range(self._micro_batch_num):
                if !stage.is_first_stage:
                    order_list.append(MetaStep(micro, MetaStepType.FWD_RECV, stage))
                order_list.append(MetaStep(micro, MetaStepType.FORWARD, stage))
                if !stage.is_last_stage:
                    order_list.append(MetaStep(micro, MetaStepType.FWD_SEND, stage))

            for micro in range(self._micro_batch_num):
                if !stage.is_last_stage:
                    order_list.append(MetaStep(micro, MetaStepType.BWD_RECV, stage))
                order_list.append(MetaStep(micro, MetaStepType.BACKWARD, stage))
                if !stage.is_first_stage:
                    order_list.append(MetaStep(micro, MetaStepType.BWD_SEND, stage))
            self.exec_order[stage] = order_list

    def run_microbatches(
        self,
        arg_mbs,
        kwarg_mbs
    ):
        recv_out = {}
        send_out = {}
        for cur_step in self.exec_order[self.stage.stage_index]:
            if cur_step.type == MetaStepType.FORWARD:
                micro_index = cur_step.micro_index
                args = arg_mbs[micro_mbs]
                if !self.stage.is_first_stage:
                    for recv in self.stage.get_fwd_recv():
                        out = recv()
                    out = self.stage.forward_func(*arg_mbs, **kwarg_mbs)
                
            elif cur_step.type == MetaStepType.BACKWARD:
                
        return out

    def run(
        self,
        *args,
        **kwargs
    ):
        args, kwargs = self.split_microbatches(args, kwargs)
        out = run_microbatches(args, kwargs)


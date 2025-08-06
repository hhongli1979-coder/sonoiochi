from abc import ABC, abstractmethod
from .utils import _MicroBatch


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
        kwarg_mbs,
        label_mbs,
        losses
    ):
        raise NotImplementedError

    @abstractmethod
    def run(
        self,
        *args,
        **kwargs
    ):
        raise NotImplementedError

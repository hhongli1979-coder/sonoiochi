import logging
from enum import Enum, auto
from dataclasses import dataclass
from .api import MixedPrecisionPolicy
import mindspore as ms
import mindspore.nn as nn
from mindspore import _no_grad
from mindspore.mint.distributed import get_rank

class ShardedState(Enum):
    """参数分片状态"""
    SHARDED = auto()  # 参数已分片
    UNSHARDED = auto()  # 参数未分片
    SHARDED_POST_FORWARD = auto()  # 前向传播后的分片状态

class FSDPParam:
    """管理FSDP中单个参数的分片和取消分片"""
    
    def __init__(
        self,
        param: ms.Parameter,
        process_group_size: int,
        device: str,
        mp_policy: MixedPrecisionPolicy
    ):
        self.orig_param = param
        self.orig_shape = param.shape
        self.orig_numel = param.numel()
        self.orig_dtype = param.dtype

        self.process_group_size = process_group_size
        self.device = device
        self.mp_policy = mp_policy
        
        self.sharded_state = ShardedState.UNSHARDED
        self._init_sharded_param()
        self.to_sharded()

    def _init_sharded_param(self):
        """初始化分片参数"""
        orig_param = self.orig_param

        # 计算每个分片的大小
        # no need to be exact division
        full_numel = orig_param.size
        self.sharded_numel = (full_numel + self.process_group_size - 1) // self.process_group_size
        # print("sharded numel:", self.sharded_numel)
        # 创建分片参数
        # currently shard all params, bias/norm included
        # self.sharded_param = ms.Parameter(
        #     ms.ops.Zeros()(self.sharded_numel, orig_param.dtype),
        #     requires_grad=orig_param.requires_grad,
        #     name=self.orig_param.name
        # )
        # self.sharded_param.copy_(orig_param.view(-1)[:self.sharded_numel])
        shard_id = get_rank()
        self.sharded_param = ms.ops.split(orig_param.view(-1), full_numel // self.process_group_size, axis=0)[shard_id]
        logging.warning("sharded param for %s with orig shape %s and current shape %s" % (self.orig_param.name, self.orig_shape, self.sharded_param.shape))

    def to_sharded(self):
        """转换为分片状态"""
        if self.sharded_state != ShardedState.SHARDED:
            # 释放非分片参数内存
            self._free_unsharded_param()
            self.sharded_state = ShardedState.SHARDED

    @_no_grad()
    def _init_unsharded_param(self):
        # return
        # if self.orig_param.shape != self.orig_shape:
        self.sharded_param.assign_value(self.orig_param)
        unsharded_tensor = ms.tensor(shape=self.orig_shape, dtype=self.orig_dtype)
        self.orig_param.assign_value(unsharded_tensor)
        print("alloc unsharded param: shape", self.orig_shape)

    @_no_grad()
    def _free_unsharded_param(self):
        self.orig_param.assign_value(self.sharded_param)
        print("_free_unsharded_param:", self.orig_param.name, id(self.orig_param), self.orig_param.shape, self.sharded_param.sum())
        pass

    def to_unsharded(self):
        """转换为非分片状态"""
        print("=====unsharding now=====", flush=True)
        if self.sharded_state != ShardedState.UNSHARDED:
            self.sharded_state = ShardedState.UNSHARDED

    @property
    def is_sharded(self) -> bool:
        return self.sharded_state == ShardedState.SHARDED
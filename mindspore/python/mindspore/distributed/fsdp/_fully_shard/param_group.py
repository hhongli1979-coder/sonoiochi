from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional, Tuple
import logging
import mindspore as ms
import mindspore.nn as nn
from mindspore.communication import get_group_size, get_rank
import numpy as np

from .api import MixedPrecisionPolicy, OffloadPolicy
from .param import FSDPParam, ShardedState
from .common import _all_gather_params, split_with_sizes_copy, chunk_cat_for_reduce_scatter

class TrainingState(Enum):
    """描述FSDP状态/参数组的训练状态"""
    FORWARD = auto()  # 前向传播
    PRE_BACKWARD = auto()  # 反向传播前
    POST_BACKWARD = auto()  # 反向传播后
    IDLE = auto()  # 空闲状态

@dataclass
class FSDPCommContext:
    """FSDP通信上下文,在FSDP状态/参数组之间共享"""
    
    def lazy_init(self, device: str):
        """延迟初始化通信上下文"""
        self.device = device
        self.all_gather_state = None
        self.reduce_scatter_state = None
        self.post_forward_order: List[FSDPParamGroup] = []  # 用于显式反向预取的后向顺序

class AllGatherResult:
    """保存all-gather操作的结果"""
    def __init__(self, output: ms.Tensor, event: Optional[ms.Event] = None):
        self.output = output
        self.event = event

class ReduceScatterResult:
    """保存reduce-scatter操作的结果"""
    def __init__(self, output: ms.Tensor, event: Optional[ms.Event] = None):
        self.output = output
        self.event = event

class FSDPParamGroup:
    """
    这个类表示一个要一起通信的参数组。
    """
    def __init__(
        self,
        params: List[ms.Parameter],
        module: nn.Cell,
        process_group_size: int,
        device: str,
        mp_policy: MixedPrecisionPolicy,
        offload_policy: OffloadPolicy,
    ):
        self.module = module
        self.process_group_size = process_group_size
        self.device = device
        self.mp_policy = mp_policy
        self.offload_policy = offload_policy
        
        # 创建FSDP参数
        logging.warning("init fsdp param group!")
        self.fsdp_params = [
            FSDPParam(
                param=param,
                process_group_size=process_group_size,
                device=device,
                mp_policy=mp_policy
            )
            for param in params
        ]
        
        # 状态
        self._training_state = TrainingState.IDLE
        self.comm_ctx = FSDPCommContext()
        
        # 通信和通信/计算重叠相关
        self.reduce_grads = True  # 是否规约梯度
        self.all_reduce_grads = True  # 是否all-reduce梯度
        self.reshard_after_backward = True  # 反向传播后是否重新分片
        self.unshard_async_op = True  # 取消分片是否异步
        self.unshard_in_backward = True  # 是否在反向传播中取消分片
        
        # 是否已经初始化
        self._initialized = False
        self._register_hook_for_params()
    ## ops backward hook 
    ## tensor hook: grad -> cell backward hook
    def _register_hook_for_params(self):
        """ register backward hook for each params. """
        for fsdp_param in self.fsdp_params:
            target = fsdp_param.orig_param
            if target.requires_grad:
                target.grad = ms.tensor(shape=fsdp_param.sharded_param.shape, dtype=target.dtype)
                print("register tensor hook for ", target.name, flush=True)
                target.register_hook(self._make_param_hook(target))

    def _make_param_hook(
            self,
            param
        ):
        """ make closure function as the param hook. """
        def param_hook(grad):
            print("full grad attached in tensor hook", param.name, flush=True)
            param.full_grad = grad
            return param.grad

        return param_hook

        
    def lazy_init(self):
        """延迟初始化"""
        if self._initialized:
            return
            
        self.comm_ctx.lazy_init(self.device)
        self._initialized = True
        
    def pre_forward(self, module: nn.Cell, inputs: tuple):
        """前向传播前的处理"""
        logging.warning("in the pre forward pass")
        self._training_state = TrainingState.FORWARD
        
        # 取消分片以便前向计算
        self.unshard(async_op=self.unshard_async_op)
        self.wait_for_unshard()
        
        # 如果需要,转换输入dtype
        if self.mp_policy.cast_forward_inputs and self.mp_policy.param_dtype:
            inputs = self._cast_forward_inputs(inputs)

        # for param in self.fsdp_params:
        #     param = hook(param)
        # setattr
        return inputs

    def post_forward(self, module: nn.Cell, inputs: tuple, output: any):
        """前向传播后的处理"""
        logging.warning("in the post forward pass")
        # 重新分片以节省内存
        self.reshard()

        # 如果需要,转换输出dtype
        if self.mp_policy.output_dtype is not None:
            output = self._cast_forward_outputs(output)

        self._training_state = TrainingState.IDLE
        return output

    def pre_backward(self, default_prefetch: bool = True):
        """反向传播前的处理"""
        logging.warning("in the pre backward pass")
        self._training_state = TrainingState.PRE_BACKWARD

        if self.unshard_in_backward:
            # 取消分片以便反向计算
            self.unshard(async_op=self.unshard_async_op)
            self.wait_for_unshard()

    def post_backward(self):
        """反向传播后的处理"""
        logging.warning("in the post backward pass")
        self._training_state = TrainingState.POST_BACKWARD
        
        if self.reduce_grads:
            # 收集和规约梯度
            # for fsdp_param in self.fsdp_params:
                # fsdp_param.orig_param.grad = fsdp_param.orig_param.full_grad.view(-1)[:fsdp_param.sharded_numel]
            
            grads = [fsdp_param.orig_param.full_grad.view(self.process_group_size, -1) for fsdp_param in self.fsdp_params]
            
            grads = chunk_cat_for_reduce_scatter(grads, self.process_group_size)

            for idx, fsdp_param in enumerate(self.fsdp_params):
                fsdp_param.orig_param.grad.copy_(grads[idx])
                print("final param grad:", fsdp_param.orig_param, fsdp_param.orig_param.grad.sum(), flush=True)                

        if self.reshard_after_backward:
            # 重新分片以节省内存
            self.reshard()

        self._training_state = TrainingState.IDLE
        
    def reshard(self):
        """重新分片参数"""
        for fsdp_param in self.fsdp_params:
            fsdp_param.to_sharded()
        self._sharded_state = ShardedState.SHARDED
            
    def unshard(self, async_op: bool = False):
        """优化的取消分片实现"""
        # 如果已经取消分片则返回
        if all(not p.is_sharded for p in self.fsdp_params):
            return

        # 收集需要all-gather的参数
        params_to_gather = [p.sharded_param for p in self.fsdp_params if p.is_sharded]
        if not params_to_gather:
            return

        # 执行all-gather
        if async_op:
            # stream = self._create_stream()
            # with ms.hal.StreamCtx(stream):
            output = _all_gather_params(
                params_to_gather,
                self.process_group_size,
                async_op=True
            )
            event = self._record_event()
            self._all_gather_result = AllGatherResult(output, event)
        else:
            output = _all_gather_params(
                params_to_gather,
                self.process_group_size,
                async_op=False
            )
            self._all_gather_result = AllGatherResult(output)
            
        # 更新参数状态
        for param in self.fsdp_params:
            param.to_unsharded()
        self._sharded_state = ShardedState.UNSHARDED

    @property
    def is_sharded(self) -> bool:
        return self._sharded_state == ShardedState.SHARDED

    @property
    def is_unsharded(self) -> bool:
        return self._sharded_state == ShardedState.UNSHARDED
            
    def get_unsharded_params(self) -> List[ms.Parameter]:
        """获取未分片的参数列表"""
        return [p.unsharded_param for p in self.fsdp_params]
        
    def _cast_forward_inputs(self, inputs: any):
        """转换前向传播输入的dtype"""
        if isinstance(inputs, (tuple, list)):
            return type(inputs)(self._cast_forward_inputs(x) for x in inputs)
        elif isinstance(inputs, dict):
            return {k: self._cast_forward_inputs(v) for k, v in inputs.items()}
        elif isinstance(inputs, ms.Tensor):
            return inputs.astype(self.mp_policy.param_dtype)
        return inputs
        
    def _cast_forward_outputs(self, outputs: any):
        """转换前向传播输出的dtype"""
        if isinstance(outputs, (tuple, list)):
            return type(outputs)(self._cast_forward_outputs(x) for x in outputs)
        elif isinstance(outputs, dict):
            return {k: self._cast_forward_outputs(v) for k, v in outputs.items()}
        elif isinstance(outputs, ms.Tensor):
            return outputs.astype(self.mp_policy.output_dtype)
        return outputs
        
    @staticmethod
    def _prefetch_unshard(target_group: 'FSDPParamGroup', stage: str):
        """预取参数的取消分片操作"""
        if stage == "forward":
            target_group.unshard(async_op=True)
        elif stage == "backward":
            if target_group.unshard_in_backward:
                target_group.unshard(async_op=True)

    def wait_for_unshard(self):
        """等待取消分片操作完成并将结果拷贝回原始参数"""
        print("lllllll", flush=True)
        if hasattr(self, '_all_gather_result'):
            if self._all_gather_result.event is not None:
                # 等待异步操作完成
                self._all_gather_result.event.wait()
                handle, gathered_tensor = self._all_gather_result.output
                handle.wait() # @todo
                world_size = self.process_group_size
                num_params = len(self.fsdp_params)

                gathered_tensor = gathered_tensor.view(world_size, -1)
                for fsdp_param in self.fsdp_params:
                    fsdp_param._init_unsharded_param()
                gen = [fsdp_param.orig_param for fsdp_param in self.fsdp_params]
                # if all_gather_output.dtype == torch.uint8:
                #     out = [t.view(world_size, -1).view(torch.uint8) for t in gen]
                # else:
                out = [t.view(world_size, -1) for t in gen]
                print("split_with_sizes_copy:", gen, flush=True)
                # 首先按照参数数量切分
                split_with_sizes_copy(
                    gathered_tensor,
                    [fsdp_param.sharded_numel for fsdp_param in self.fsdp_params], #@todo refine
                    dim=1,
                    out=out
                )

                for param in gen:
                    print("after copy out:", param.name, param.shape,  param.sum(), flush=True)

    def finalize_backward(self):
        """完成反向传播,清理中间状态"""
        # 清理all-gather结果
        if hasattr(self, '_all_gather_result'):
            del self._all_gather_result
            
        # 清理reduce-scatter结果    
        if hasattr(self, '_reduce_scatter_result'):
            del self._reduce_scatter_result
            
        # 重置通信上下文
        self.comm_ctx = FSDPCommContext()
        self.comm_ctx.lazy_init(self.device)
        
    def _create_stream(self):
        """创建CUDA流用于异步操作"""
        if not hasattr(self, '_stream'):
            self._stream = ms.hal.Stream()
        return self._stream
        
    def _record_event(self):
        """记录CUDA事件"""
        if not hasattr(self, '_event'):
            self._event = ms.hal.Event(enable_timing=True)
        self._event.record()
        return self._event 
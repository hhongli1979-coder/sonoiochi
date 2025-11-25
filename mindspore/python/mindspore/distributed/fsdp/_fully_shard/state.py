import logging
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import mindspore as ms
import mindspore.nn as nn
from mindspore.common.api import _PyNativeExecutor
from mindspore.communication import get_group_size, get_rank

from .api import MixedPrecisionPolicy
from .param_group import FSDPCommContext, FSDPParamGroup, TrainingState

logger = logging.getLogger("mindspore.parallel.fsdp.state")

@dataclass
class FSDPStateContext:
    """FSDP状态之间共享的上下文"""
    def __init__(self) -> None:
        # 所有FSDP状态
        self.all_states: List[FSDPState] = []
        # 当前迭代的前向根状态
        self.iter_forward_root: Optional[FSDPState] = None
        # 反向传播最终回调是否已排队
        self.post_backward_final_callback_queued: bool = False
        # 是否是最后一次反向传播
        self.is_last_backward: bool = True
        # 优化器后的可选事件
        self.post_optim_event: Optional[ms.Event] = None

class FSDPState:
    """FSDP状态管理类"""
    def __init__(self) -> None:
        self._fsdp_param_group: Optional[FSDPParamGroup] = None
        self._is_root: Optional[bool] = None  # 在延迟初始化时设置
        self._state_ctx = FSDPStateContext()
        self._comm_ctx = FSDPCommContext()
        self._training_state: TrainingState = TrainingState.IDLE
        self._states_to_forward_prefetch: List[FSDPState] = []
        self._states_to_backward_prefetch: List[FSDPState] = []

    def init(
        self,
        module: nn.Cell,
        device: str,
        mp_policy: MixedPrecisionPolicy,
    ) -> None:
        """初始化FSDP状态"""
        self._module = module
        self._device = device
        self._mp_policy = mp_policy
        
        # 注册单个模块的前向钩子
        self._pre_forward_hook_handle = module.register_forward_pre_hook(
            self._pre_forward
        )
        self._post_forward_hook_handle = module.register_forward_hook(
            self._post_forward
        )

        self._pre_forward_hook_handle = module.register_backward_pre_hook(
            self._pre_backward
        )

        # 设置position_grad=None时，第一个step不触发，[第二个step触发]；同时，触发在tensor hook之前
        # 设置position_grad=0时，第一个step正常触发，触发在tensor hook之前
        # self._post_forward_hook_handle = module.register_backward_hook(
        #     self._post_backward
        # )

    def _lazy_init(self) -> None:
        """延迟初始化,确定根状态"""
        if self._is_root is not None:
            return  # 已初始化
        
        self._is_root = True
            
        root_module = self._module
        visited_states: Set[FSDPState] = set()
        
        for module_name, module in root_module.cells_and_names():
            if (state := self._get_module_fsdp_state(module)) is None:
                continue
            if module is not root_module:
                if state not in visited_states and state._is_root is not None:
                    raise RuntimeError(
                        "FSDP state has already been lazily initialized for "
                        f"{module_name}\nFSDP requires running forward through "
                        "the root module first"
                    )
                state._is_root = False
            self._state_ctx.all_states.append(state)
            visited_states.add(state)
            
        if self._fsdp_param_group:
            # 对于根状态,前向后不重新分片
            self._fsdp_param_group.post_forward_mesh_info = None
            
        self._init_shared_state()
        
        # 参数组延迟初始化
        for state in self._state_ctx.all_states:
            if state._fsdp_param_group:
                state._fsdp_param_group.lazy_init()

    def _init_shared_state(self) -> None:
        """初始化共享状态"""
        self._comm_ctx.lazy_init(self._device)
        for state in self._state_ctx.all_states:
            state._state_ctx = self._state_ctx
            state._comm_ctx = self._comm_ctx
            if fsdp_param_group := state._fsdp_param_group:
                fsdp_param_group.comm_ctx = self._comm_ctx

    def _root_pre_forward(
        self, module: nn.Cell, inputs: Tuple[Any, ...]
    ) -> Tuple[Any, ...]:
        self._lazy_init()
        if self._state_ctx.iter_forward_root is not None:
            return inputs
        self._state_ctx.iter_forward_root = self
        return inputs

    def _pre_forward(
        self, module: nn.Cell, inputs: Tuple[Any, ...]
    ) -> Tuple[Any, ...]:
        """前向传播前的处理"""
        # 如果在反向传播前状态,直接返回
        if self._training_state == TrainingState.PRE_BACKWARD:
            return inputs

        self._training_state = TrainingState.FORWARD
        inputs = self._root_pre_forward(module, inputs)

        # 转换输入dtype @tocheck
        if self._mp_policy.cast_forward_inputs and self._mp_policy.param_dtype:
            inputs = self._cast_forward_inputs(inputs)
            
        if self._fsdp_param_group:
            inputs = self._fsdp_param_group.pre_forward(module, inputs)
            
        # 预取参数 #@tocheck
        for fsdp_state in self._states_to_forward_prefetch:
            if (target_param_group := fsdp_state._fsdp_param_group) is not None:
                FSDPParamGroup._prefetch_unshard(target_param_group, "forward")
                
        return inputs

    def _post_forward(
        self, module: nn.Cell, inputs: Any, outputs: Any
    ) -> Any:
        """前向传播后的处理"""
        # 如果在反向传播前状态,直接返回
        if self._training_state == TrainingState.PRE_BACKWARD:
            return outputs
            
        if self._fsdp_param_group:
            outputs = self._fsdp_param_group.post_forward(module, inputs, outputs)
            
        self._training_state = TrainingState.IDLE

        # @tocheck
        if self._state_ctx.iter_forward_root is self:
            if all_gather_state := self._comm_ctx.all_gather_state:
                # 释放最后的all-gather结果
                self._comm_ctx.all_gather_state = None
            self._state_ctx.iter_forward_root = None

        if self._mp_policy.output_dtype is not None:
            outputs = self._cast_forward_outputs(outputs)
            
        return outputs

    def _pre_backward(self, module: nn.Cell, grad_output: ms.Tensor) -> ms.Tensor:
        """反向传播前的处理"""
        self._training_state = TrainingState.PRE_BACKWARD
        self._register_root_post_backward_final_callback()

        if self._fsdp_param_group:
            default_prefetch = len(self._states_to_backward_prefetch) == 0
            self._fsdp_param_group.pre_backward(default_prefetch)

        # 预取参数
        for fsdp_state in self._states_to_backward_prefetch:
            if (target_param_group := fsdp_state._fsdp_param_group) is not None:
                FSDPParamGroup._prefetch_unshard(target_param_group, "backward")

        return grad_output

    # @tocheck validate
    def _post_backward(
        self, module: nn.Cell, inputs: Any, outputs: Any
    ) -> Any:
        print("trigger state post backward")
        if self._fsdp_param_group:        
            self._fsdp_param_group.post_backward()

    def _root_post_backward_final_callback(self) -> None:
        """根状态反向传播后的最终回调"""
        logger.debug("FSDP::root_post_backward")
        logging.warning("trigger root_post_backward_final_callback")
        
        for state in self._state_ctx.all_states:
            fsdp_param_group = state._fsdp_param_group
            if fsdp_param_group and (
                fsdp_param_group.is_unsharded
                or not fsdp_param_group.unshard_in_backward
            ):
                # 运行post_backward
                fsdp_param_group.post_backward()
                
            state._training_state = TrainingState.IDLE
            if fsdp_param_group:
                fsdp_param_group._training_state = TrainingState.IDLE
                
            if self._state_ctx.is_last_backward:
                state._finalize_backward()
                
        if self._state_ctx.is_last_backward:
            self._comm_ctx.post_forward_order.clear()
            if self._comm_ctx.reduce_scatter_state is not None:
                self._comm_ctx.reduce_scatter_state = None
                
        self._state_ctx.post_backward_final_callback_queued = False

    def _finalize_backward(self) -> None:
        """完成反向传播"""
        if self._fsdp_param_group:
            self._fsdp_param_group.finalize_backward()

    def _register_root_post_backward_final_callback(self):
        """注册根状态反向传播后的最终回调"""
        if self._state_ctx.post_backward_final_callback_queued:
            return
            
        self._state_ctx.post_backward_final_callback_queued = True
        _PyNativeExecutor().queue_backward_final_callback(self._root_post_backward_final_callback)

    @staticmethod
    def _get_module_fsdp_state(module: nn.Cell) -> Optional['FSDPState']:
        """获取模块的FSDP状态"""
        if hasattr(module, '_fsdp_state'):
            return module._fsdp_state
        return None

    def _cast_forward_inputs(self, inputs: Any) -> Any:
        """转换前向传播输入的dtype"""
        if isinstance(inputs, ms.Tensor):
            return inputs.astype(self._mp_policy.param_dtype)
        elif isinstance(inputs, (tuple, list)):
            return type(inputs)(self._cast_forward_inputs(x) for x in inputs)
        elif isinstance(inputs, dict):
            return {k: self._cast_forward_inputs(v) for k, v in inputs.items()}
        return inputs

    def _cast_forward_outputs(self, outputs: Any) -> Any:
        """转换前向传播输出的dtype"""
        if isinstance(outputs, ms.Tensor):
            return outputs.astype(self._mp_policy.output_dtype)
        elif isinstance(outputs, (tuple, list)):
            return type(outputs)(self._cast_forward_outputs(x) for x in outputs)
        elif isinstance(outputs, dict):
            return {k: self._cast_forward_outputs(v) for k, v in outputs.items()}
        return outputs
import logging
from typing import Union, List, Optional, Callable, Set, Dict
import mindspore as ms
import mindspore.nn as nn
from mindspore.communication import get_group_size, get_rank
from .api import MixedPrecisionPolicy, OffloadPolicy
from .state import FSDPState
from .param_group import FSDPParamGroup

def _init_default_mesh():
    """初始化默认的设备网格"""
    world_size = get_group_size()
    rank = get_rank()
    # return DistributedTensor(
    #     shape=(world_size,),
    #     init_value=rank,
    #     dtype=ms.int32
    # )

def _get_managed_modules(module: nn.Cell) -> List[nn.Cell]:
    """
    获取需要管理的模块列表。
    
    Args:
        modules: 输入模块列表
        
    Returns:
        需要管理的模块列表
    """
    managed_modules = []
    visited_modules: Set[nn.Cell] = set()
    
    def _collect_modules(module: nn.Cell):
        if module in visited_modules:
            return
        visited_modules.add(module)
        
        # 如果模块已经是FSDP模块,跳过
        if hasattr(module, '_is_fsdp_module'):
            return
            
        # 收集子模块
        for child in module.cells():
            _collect_modules(child)
            
        # 如果模块有参数,添加到管理列表
        if list(module.get_parameters()):
            managed_modules.append(module)
            
    for module in module.cells(): # @tocheck if only one?
        _collect_modules(module)
        
    return managed_modules

def _wrap_module_with_fsdp(
    module: nn.Cell,
    state: FSDPState,
    process_group_size: Optional[int] = 1, #@tocheck None
) -> None:
    """
    用FSDP包装模块。
    
    Args:
        module: 要包装的模块
        state: FSDP状态
        process_group_size: 进程组大小,如果为None则使用全局大小
    """
    # # 如果已经是FSDP模块,跳过
    # if hasattr(module, '_is_fsdp_module'):
    #     return
        
    # # 获取进程组大小
    # if process_group_size is None:
    #     process_group_size = get_group_size()
        
    # 创建参数组
    managed_modules = _get_managed_modules(module)
    logging.warning("managed moduels %s" % managed_modules)
    params = list([x for subcell in managed_modules for x in subcell.get_parameters(expand=False)]) # @tocheck expand=False trigger bug!
    logging.warning("managed params %s" % params)
    
    if params:
        param_group = FSDPParamGroup(
            params=params,
            module=module,
            process_group_size=process_group_size,
            device=state._device,
            mp_policy=state._mp_policy,
            offload_policy=state._offload_policy,
        )
        state._fsdp_param_group = param_group
        
    # 包装模块
    module.__class__ = type(
        f"FSDP{module.__class__.__name__}",
        (FSDPModule, module.__class__),
        {}
    )
    module._is_fsdp_module = True
    module._fsdp_state = state

def fully_shard(
    module: Union[nn.Cell, List[nn.Cell]],
    *,
    mesh = None, #: Optional[DistributedTensor] = None,
    reshard_after_forward: Union[bool, int] = True,
    shard_placement_fn: Optional[Callable[[ms.Parameter], Optional[int]]] = None,
    mp_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),
    offload_policy: OffloadPolicy = OffloadPolicy(),
):
    """
    将FSDP应用于模块。这会将模块的参数分片到进程组中,并在需要时自动处理all-gather。

    Args:
        module: 要应用FSDP的模块或模块列表
        mesh: 用于分片的设备网格。如果为None,则使用默认的全局网格
        reshard_after_forward: 是否在前向传播后重新分片参数。如果为整数,则表示重新分片到的组大小
        shard_placement_fn: 可选函数,用于确定每个参数的分片策略
        mp_policy: 混合精度策略
        offload_policy: 卸载策略

    Returns:
        应用了FSDP的模块
    """
    # # 初始化设备网格
    # if mesh is None:
    #     mesh = _init_default_mesh()

    # 获取所有需要管理的模块
    

    # 初始化FSDP状态
    state = FSDPState()
    state.init(
        module=module,
        device=ms.get_context("device_target"),
        mp_policy=mp_policy
    )
    state._offload_policy = offload_policy

    # 应用FSDP包装
    process_group_size = get_group_size() if isinstance(reshard_after_forward, bool) else reshard_after_forward
    _wrap_module_with_fsdp(module, state, process_group_size)

    return module

class FSDPModule(nn.Cell):
    """
    FSDP模块包装器,提供参数分片和all-gather功能。
    """
    def __init__(self):
        super().__init__()
        self._is_fsdp_module = True
        
    def _get_fsdp_state(self) -> FSDPState:
        """获取FSDP状态"""
        if not hasattr(self, '_fsdp_state'):
            raise RuntimeError("FSDP state not found")
        return self._fsdp_state
        
    def reshard(self):
        """重新分片模块的参数"""
        state = self._get_fsdp_state() 
        if state._fsdp_param_group:
            state._fsdp_param_group.reshard()

    def unshard(self, async_op: bool = False):
        """
        通过分配内存和all-gather参数来取消分片。
        
        Args:
            async_op: 是否异步执行
        """
        state = self._get_fsdp_state()
        param_group = state._fsdp_param_group
        if param_group:
            param_group.lazy_init()
            param_group.unshard(async_op=async_op)
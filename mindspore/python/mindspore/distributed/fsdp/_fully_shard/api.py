from dataclasses import dataclass
from typing import Optional
import mindspore as ms

@dataclass(frozen=True)
class MixedPrecisionPolicy:
    """
    配置FSDP的混合精度策略。这在模块级别应用混合精度,而不是操作级别。
    
    属性:
        param_dtype (Optional[ms.dtype]): 指定非分片参数的dtype,因此也是前向/后向计算和参数all-gather的dtype。
            如果为None,则非分片参数使用原始dtype。优化器步骤使用原始dtype的分片参数。
        reduce_dtype (Optional[ms.dtype]): 指定梯度规约(reduce-scatter或all-reduce)的dtype。
            如果为None但param_dtype不为None,则规约使用计算dtype。
        output_dtype (Optional[ms.dtype]): 指定浮点前向输出的dtype。可用于实现不同模块有不同混合精度策略的情况。
        cast_forward_inputs (bool): 指定FSDP是否应将前向的浮点输入张量转换为param_dtype。
    """
    param_dtype = None
    reduce_dtype = None  
    output_dtype = None
    cast_forward_inputs: bool = True

    def __post_init__(self):
        # 如果reduce_dtype与param_dtype相同,则将reduce_dtype设为None,因为不需要额外的类型转换
        if self.param_dtype == self.reduce_dtype:
            object.__setattr__(self, "reduce_dtype", None)

@dataclass 
class OffloadPolicy:
    """基类表示无卸载策略,仅用作offload_policy参数的默认值"""
    pass

@dataclass
class CPUOffloadPolicy(OffloadPolicy):
    """
    此卸载策略将参数、梯度和优化器状态卸载到CPU。分片参数在all-gather之前从主机复制到设备。
    根据reshard_after_forward,all-gather的参数被释放。分片梯度在反向传播中从设备复制到主机,
    优化器步骤在CPU上运行,使用CPU优化器状态。

    属性:
        pin_memory (bool): 是否固定分片参数和梯度内存。固定内存允许更高效的H2D/D2H复制,
            并允许复制与计算重叠。但是固定内存不能被其他进程使用。如果CPU内存不足,
            请将此设置为False。
    """
    pin_memory: bool = True 
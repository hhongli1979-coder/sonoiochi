## 高可用代码解耦

## 高可用特性梳理

| 特性名 | 依赖说明 | 依赖接口 |
| ----- | -------- | ------- |
| TTP | | |
| UCE | | |
| HCCE | | |
| ARF | | |
| RSC | | |
| 借轨 | | |
| TRE | | |

## 运行时依赖

### AscendKernelExecutor::LaunchKernel 执行需要执行一些callback用来插入一些算子
（`mindspore/ccsrc/plugin/ascend/kernel_executor/ascend_kernel_executor.cc` ： `AscendKernelExecutor::LaunchKernel`）
- 在确定性ckpt 和 TRE STEP级快恢场景下执行权重的从 `device` 到 `host` 的异步copy 【是否可以添加到 on_step_begin 里面】
- 在确定性ckpt 和 TRE STEP级快恢场景下，插入 `wait event` 算子，在权重异步copy完之后，才能进入到优化器更新
- UCE的HBM故障场景下，需要插入 `event` 记录优化器的开始和结束时间，用来传给mindio判断是否支持故障恢复
- CCAE 场景下，在`通信算子`执行前后分别插入一个 `event` 用来记录通信算子的开始和结束时间
- 获取 `kernel_mod->Launch(` 的返回值，在执行失败的场景下， 设置 UCE 和 ARF 的一些 flag

文件 `mindspore/ccsrc/plugin/ascend/kernel_executor/ascend_kernel_executor.cc` 中的 `AscendKernelExecutor::SetUceError()` 和 `void AscendKernelExecutor::SetUceError()` 挪出来

### SyncStreamForCopy 这个函数的返回值需要做特殊处理
`mindspore/ccsrc/plugin/ascend/res_manager/ascend_res_manager.cc` : `SyncStreamForCopy`

函数 `SyncStreamForCopy(` 中需要对 UCE 和 特殊处理，实际会走到吗？如果要加回调函数如何加呢？

`AscendResManager::GetOptimizerTimestamps()`、`AscendResManager::StopDevice`和`AscendResManager::GetCopyDataStream()`需要移到高可用目录吗？


### ErrorManagerAdapter::TaskExceptionCallback 中需要执行UCE相关的判断

`mindspore/ccsrc/plugin/ascend/res_manager/hal_manager/ascend_err_manager.cc`

### RunAscendApi 的异常处理

`mindspore/ccsrc/plugin/ascend/res_manager/symbol_interface/symbol_utils.h`

### IsRunningFailed 的异常处理

`mindspore/ccsrc/runtime/core/actors/base/actor_common.cc`

`bool IsRunningFailed(const OpContext<KernelTensor> *context) {`

`void AllocMemAndCopyForParameter(` 在 ARF 场景下，因为权重是从别的卡上 d2d copy 的，因此无需做本机 h2d 的 copy

### data_prepare 是不是运行时提供一个接口，在恢复阶段做 d2d copy，而不是每次在运行时都做判断
mindspore/ccsrc/runtime/core/actors/base/data_prepare_actor.cc

### KernelRunner::IsRunningFailed 异常处理

`mindspore/ccsrc/runtime/core/actors/base/kernel_runner.cc` `bool KernelRunner::IsRunningFailed(const OpContext<KernelTensor> *context) {`

### 高性能模式的判断

`mindspore/ccsrc/runtime/core/actors/base/super_kernel_actor.cc`

UCEException::IsEnableUCE(),

### CheckUceBeforeGraphRun 和 GraphScheduler::ProcessUceError 异常处理

`mindspore/ccsrc/runtime/core/graph_scheduler/base/graph_scheduler.cc`

### CollectiveManager::ResumeHcclComm 接口

`mindspore/ccsrc/runtime/hardware_abstract/collective/collective_manager.cc`

`bool CollectiveManager::ResumeHcclComm()`

`UCEException::GetInstance().set_force_stop_flag(false);`

### DeviceContextManager::SyncAllStreams() 异常处理

`mindspore/ccsrc/runtime/hardware_abstract/device_context/device_context_manager.cc`

DeviceContextManager::SyncAllStreams()

### RunMstxApi 异常处理

`mindspore/ccsrc/tools/profiler/mstx/mstx_symbol.h`

### aclnn 算子异常处理

`mindspore/ops/kernel/ascend/acl_ir/op_api_exec.h`

CHECK_AND_THROW_RECOVERABLE_ERROR

### OpApiUtil::NeedRebuildWorkspaceSize

mindspore/ops/kernel/ascend/acl_ir/op_api_util.cc

OpApiUtil::NeedRebuildWorkspaceSize

### HcclKernel::NeedReGetHcom()

mindspore/ops/kernel/ascend/hccl/hccl_kernel.cc `HcclKernel::NeedReGetHcom()`



/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "plugin/device/ascend/hal/hardware/ge_kernel_executor.h"

#include <algorithm>
#include "plugin/device/ascend/hal/common/ascend_utils.h"
#include "plugin/device/ascend/hal/hardware/ascend_graph_optimization.h"
#include "plugin/device/ascend/hal/device/kernel_build_ascend.h"
#include "plugin/device/ascend/kernel/aicpu/aicpu_kernel_load.h"
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_compile.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "include/common/utils/parallel_context.h"
#include "plugin/device/ascend/kernel/ascend_kernel_mod.h"
#include "acl/acl_rt.h"

#ifndef ENABLE_SECURITY
#include "toolchain/adx_datadump_callback.h"
#include "plugin/device/ascend/hal/profiler/memory_profiling.h"
#include "utils/anf_utils.h"
#include "plugin/device/ascend/hal/profiler/ascend_profiling.h"
#include "plugin/device/ascend/hal/device/profiling/profiling_manager.h"
#include "debug/data_dump/overflow_dumper.h"
#include "kernel/acl/acl_kernel_build.h"
#include "kernel/hccl/hccl_kernel_build.h"
#include "kernel/aicpu/aicpu_kernel_build.h"

using Adx::AdxRegDumpProcessCallBack;
using mindspore::device::ascend::ProfilingManager;
using mindspore::profiler::ascend::MemoryProfiling;
#endif

namespace mindspore::device::ascend {
namespace {
// TODO: mock linqingke
KernelType GetKernelTypeFromGe(const AnfNodePtr &node) { return KernelType::ACL_KERNEL; }

using AclKernelFormatList = std::vector<std::pair<std::vector<string>, std::vector<string>>>;
AclKernelFormatList GetVaildFormat(const AnfNodePtr &node) {
  auto input_num = common::AnfAlgo::GetInputTensorNum(node);
  auto output_num = AnfAlgo::GetOutputTensorNum(node);
  std::vector<std::string> inputs_format(input_num, kOpFormat_DEFAULT);
  std::vector<std::string> outputs_format(output_num, kOpFormat_DEFAULT);
  return {std::make_pair(inputs_format, outputs_format)};
}
}  // namespace
namespace {
constexpr uint32_t kFirstItem = 0;
void AclSelectKernel(const AnfNodePtr &kernel) {
  auto cand_format = GetVaildFormat(kernel);
  if (cand_format.empty()) {
    MS_LOG(EXCEPTION) << "The kernel: " << kernel->fullname_with_scope()
                      << " does not have a supported dynamic shape format on the Ascend platform.";
  }

  // Currently only the first legal format is used.
  auto &input_formats = cand_format.at(kFirstItem).first;
  auto &output_formats = cand_format.at(kFirstItem).second;
  std::vector<TypeId> input_types;
  std::vector<TypeId> output_types;
  // TODO: need check by yongqiang and sijia
  std::vector<kernel::KernelObjectType> input_object_types;
  std::vector<kernel::KernelObjectType> output_object_types;

  for (size_t i = 0; i < common::AnfAlgo::GetInputTensorNum(kernel); i++) {
    input_types.push_back(AnfAlgo::GetInputDeviceDataType(kernel, i));
    input_object_types.push_back(kernel::KernelObjectType::TENSOR);
  }
  for (size_t i = 0; i < AnfUtils::GetOutputTensorNum(kernel); i++) {
    output_types.push_back(common::AnfAlgo::GetOutputInferDataType(kernel, i));
    output_object_types.push_back(kernel::KernelObjectType::TENSOR);
  }
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
  MS_EXCEPTION_IF_NULL(builder);
  builder->SetKernelType(KernelType::ACL_KERNEL);
  builder->SetInputsFormat(input_formats);
  builder->SetInputsDeviceType(input_types);
  builder->SetInputsKernelObjectType(input_object_types);
  builder->SetOutputsFormat(output_formats);
  builder->SetOutputsDeviceType(output_types);
  builder->SetOutputsKernelObjectType(output_object_types);
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), kernel.get());
}

bool GeKernelBuild(const std::vector<CNodePtr> &kernels) {
  for (auto kernel : kernels) {
    kernel::KernelModPtr kernel_mod_ptr = nullptr;
    if (AnfAlgo::GetKernelType(kernel) == KernelType::ACL_KERNEL) {
      kernel_mod_ptr = kernel::AclOpBuild(kernel);
    } else if (AnfAlgo::GetKernelType(kernel) == KernelType::HCCL_KERNEL) {
      kernel_mod_ptr = kernel::HcclOpBuild(kernel);
    } else if (AnfAlgo::GetKernelType(kernel) == KernelType::AICPU_KERNEL) {
      kernel_mod_ptr = kernel::AicpuOpBuild(kernel);
    } else {
      MS_LOG(EXCEPTION) << "The kernel: " << kernel->fullname_with_scope() << " kernel build failed, kernel type: "
                        << kernel::KernelTypeLabel(AnfAlgo::GetKernelType(kernel));
    }
    MS_EXCEPTION_IF_NULL(kernel_mod_ptr);
    AnfAlgo::SetKernelMod(kernel_mod_ptr, kernel.get());
  }
  return true;
}
}  // namespace

void GeKernelExecutor::Initialize() {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::Initialize";
  res_manager_ = dynamic_cast<GeDeviceResManager *>(device_context_->device_res_manager_.get());
  MS_EXCEPTION_IF_NULL(res_manager_);
}

void GeKernelExecutor::Destroy() {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::Destroy";
  AscendGraphOptimization::GetInstance().Reset();
  res_manager_ = nullptr;
}

void GeKernelExecutor::UnifyMindIR(const KernelGraphPtr &graph) const {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::UnifyMindIR";
  MS_EXCEPTION_IF_NULL(graph);
  AscendGraphOptimization::GetInstance().UnifyMindIR(graph);
}

void GeKernelExecutor::AddUnifyMindIRPass(const std::shared_ptr<opt::GraphOptimizer> &opt) const {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::AddUnifyMindIRPass";
  AscendGraphOptimization::GetInstance().AddUnifyMindIRPass(opt);
}

void GeKernelExecutor::AddMindIRPass(const KernelGraphPtr &graph) const {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::AddMindIRPass";
  AscendGraphOptimization::GetInstance().AscendMindIRPass(graph);
}

void GeKernelExecutor::OptimizeGraph(const FuncGraphPtr &graph) const {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::OptimizeGraph";
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  // select kernel
  const auto &kernels = kernel_graph->execution_order();
  for (auto kernel : kernels) {
    auto kernel_type = GetKernelTypeFromGe(kernel);
    if (kernel_type == KernelType::ACL_KERNEL) {
      AclSelectKernel(kernel);
    } else if (kernel_type == KernelType::HCCL_KERNEL) {
      // TODO: do hccl select kernel
    } else if (kernel_type == KernelType::AICPU_KERNEL) {
      // TODO: do custom aicpu select kernel
    } else {
      MS_LOG(EXCEPTION) << "The kernel: " << kernel->fullname_with_scope()
                        << " does not support dynamic shape on the Ascend platform, kernel type: "
                        << kernel::KernelTypeLabel(kernel_type);
    }
  }
  // insert transdata? do some pass?
}

void GeKernelExecutor::CreateKernel(const std::vector<CNodePtr> &nodes) const {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::CreateKernel";
  // TODO: some new node will be added after optimize?
  //  SelectKernelInfoAfterKernelSelect(nodes);

  // build kernel mod
  MS_LOG(INFO) << "Status record: start create kernel.";
  PROF_START(create_kernel);
  auto ret = GeKernelBuild(nodes);
  if (!ret) {
    MS_LOG(EXCEPTION) << "Kernel build error.";
  }
  PROF_END(create_kernel);
  MS_LOG(INFO) << "Status record: end create kernel.";
}

void GeKernelExecutor::LaunchDeviceLibrary() {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::LaunchDeviceLibrary";
  MS_LOG(INFO) << "Status record: start launch device library.";
  auto ret = mindspore::kernel::AicpuOpKernelLoad::GetInstance().LaunchAicpuKernelSo();
  if (!ret) {
    MS_LOG(EXCEPTION) << "Cust aicpu kernel so load failed.";
  }
  MS_LOG(INFO) << "Status record: end launch device library.";
}

void GeKernelExecutor::PreprocessBeforeRun(const FuncGraphPtr &graph) const {
  MS_LOG(WARNING) << "wyc debug, GeKernelExecutor::PreprocessBeforeRun";
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);

  // nop op -> memcpy
  const auto &nodes = kernel_graph->execution_order();
  for (const auto &node : nodes) {
    auto op_name = common::AnfAlgo::GetCNodeName(node);
    // Save the nop_op that needs to be memcpy
    static mindspore::HashSet<std::string> nop_nodes = {prim::kPrimReshape->name(), prim::kPrimExpandDims->name(),
                                                        prim::kPrimSqueeze->name(), prim::kPrimFlatten->name(),
                                                        prim::kPrimFlattenGrad->name()};
    // If the 2nd input of reshape is not a value node, then there are two inputs to select the host reshape operator
    bool is_host_reshape_op = false;
    if (op_name == prim::kPrimReshape->name()) {
      auto kernel_mod = AnfAlgo::GetKernelMod(node);
      MS_EXCEPTION_IF_NULL(kernel_mod);
      is_host_reshape_op = kernel_mod->GetKernelModType() == kernel::KernelModType::HostKernelMod;
    }
    bool nop_op_is_not_dynamic_shape = !kernel_graph->is_dynamic_shape() && nop_nodes.find(op_name) != nop_nodes.end();
    bool is_transpose_nop = (op_name == prim::kPrimTranspose->name() || op_name == prim::kPrimTransposeD->name()) &&
                            common::AnfAlgo::HasNodeAttr(kAttrNopOp, node);
    bool is_dynamic_shape_skip_execute = AnfAlgo::IsDynamicShapeSkipExecute(node);
    if (is_dynamic_shape_skip_execute || is_transpose_nop || (nop_op_is_not_dynamic_shape && !is_host_reshape_op)) {
      nop_op_to_memcpy_.insert(node);
    }
  }

  // load aicpu so
  LaunchDeviceLibrary();
  // build kernel mod
  CreateKernel(nodes);
}

bool GeKernelExecutor::PySyncRuning() const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if ((ms_context->get_param<int>(MS_CTX_EXECUTION_MODE) == kPynativeMode) &&
      ms_context->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE) &&
      !res_manager_->SyncStream(kDefaultStreamIndex)) {
    return false;
  }
  return true;
}

bool GeKernelExecutor::MemoryCopyAsync(const CNodePtr &node, const vector<AddressPtr> &inputs,
                                       const vector<AddressPtr> &outputs) const {
  MS_LOG(DEBUG) << "Launch MemoryCopyAsync instead for kernel " << node->fullname_with_scope();
  if (inputs.size() != 1 || outputs.size() != 1) {
    MS_LOG(WARNING) << "Kernel " << node->fullname_with_scope() << " input output size should be 1 but"
                    << " input size is:" << inputs.size() << " output size is:" << outputs.size();
  }

  const auto stream = AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
  MS_EXCEPTION_IF_NULL(stream);
  aclError status = aclrtMemcpyAsync(outputs[0]->addr, outputs[0]->size, inputs[0]->addr, inputs[0]->size,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
  if (status != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "MemCpyAsync op aclrtMemcpyAsync failed, ret:" << status << " destMax:" << outputs[0]->size
                  << " count:" << inputs[0]->size;
    return false;
  }
  return true;
}

bool GeKernelExecutor::GetKernelRealInputs(const CNodePtr &kernel, const vector<AddressPtr> &inputs,
                                           std::vector<AddressPtr> *real_inputs) const {
  if (AnfAlgo::GetKernelType(kernel) == KernelType::ACL_KERNEL) {
    *real_inputs = inputs;
    return true;
  }

  // for custom aicpu
  auto input_num = common::AnfAlgo::GetInputTensorNum(kernel);
  if (input_num != inputs.size()) {
    MS_LOG(ERROR) << "Input num is " << input_num << " but input address num is " << inputs.size();
    return false;
  }

  for (size_t i = 0; i < input_num; ++i) {
    auto real_index = AnfAlgo::GetInputGraphIdxByKernelIdx(kernel, i);
    if (real_index >= input_num) {
      MS_LOG(ERROR) << "Total input num is " << input_num << " but get real_index " << real_index;
      return false;
    }
    real_inputs->push_back(inputs[real_index]);
  }
  return true;
}

bool GeKernelExecutor::LaunchKernel(const CNodePtr &kernel, const vector<AddressPtr> &inputs,
                                    const vector<AddressPtr> &workspace, const vector<AddressPtr> &outputs,
                                    size_t stream_id) const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto graph_id = AnfAlgo::GetGraphId(kernel.get());
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  KernelType kernel_type = AnfAlgo::GetKernelType(kernel);
  MS_EXCEPTION_IF_NULL(kernel);
  (void)res_manager_->BindDeviceToCurrentThread(false);

  std::vector<AddressPtr> real_inputs;
  bool ret = GetKernelRealInputs(kernel, inputs, &real_inputs);
  if (!ret) {
    MS_LOG(ERROR) << "Get real input fail for kernel " << kernel->fullname_with_scope();
    return false;
  }
  auto kernel_mod = AnfAlgo::GetKernelMod(kernel);
  MS_EXCEPTION_IF_NULL(kernel_mod);

  // Stream id may not be assigned in some scenarios, such as PyNative. Use the default stream in those cases.
  auto stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  if (stream == nullptr) {
    stream = AscendStreamMng::GetInstance().GetStream(kDefaultStreamIndex);
  }
  MS_EXCEPTION_IF_NULL(stream);
#ifdef ENABLE_DEBUGGER
  if (DumpJsonParser::GetInstance().async_dump_enabled()) {
    auto register_dumper = debug::OverflowDumper::GetInstance(kAscendDevice);
    register_dumper->Init();
    register_dumper->OpDebugRegisterForStream(kernel);
  }
#endif
  // launch kernel
  if (nop_op_to_memcpy_.find(kernel) != nop_op_to_memcpy_.end()) {
    if (!MemoryCopyAsync(kernel, real_inputs, outputs)) {
      MS_LOG(ERROR) << "Memory copy failed for kernel " << kernel->fullname_with_scope();
      return false;
    }
  } else {
    MS_LOG(DEBUG) << "Begin launch kernel: " << kernel->fullname_with_scope();
    ret = kernel_mod->Launch(real_inputs, workspace, outputs, stream);
    MS_LOG(DEBUG) << "End launch kernel: " << kernel->fullname_with_scope();
    if (!ret) {
      MS_LOG(ERROR) << "Launch kernel failed, kernel full name: " << kernel->fullname_with_scope();
      return false;
    }
  }
#ifdef ENABLE_DEBUGGER
  if (DumpJsonParser::GetInstance().async_dump_enabled()) {
    auto kernel_dumper = debug::OverflowDumper::GetInstance(kAscendDevice);
    kernel_dumper->OpLoadDumpInfo(kernel);
  }
#endif
#ifndef ENABLE_SECURITY
  auto ascend_instance = profiler::ascend::AscendProfiler::GetInstance();
  MS_EXCEPTION_IF_NULL(ascend_instance);
  if (ProfilingManager::GetInstance().IsProfilingInitialized()) {
    ascend_instance->GetNodeTaskIdStreamId(kernel, graph_id, UintToInt(device_id), kernel_type, kernel_mod->task_id());
  }
#endif
  // for PyNative Sync Run mode
  return PySyncRuning();
}
}  // namespace mindspore::device::ascend

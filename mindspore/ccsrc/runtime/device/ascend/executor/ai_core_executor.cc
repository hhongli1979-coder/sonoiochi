/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ai_core_executor.h"

#include "framework/common/debug/log.h"
#include "utils/log_adapter.h"
#include "runtime/device/ascend/executor/tiling/op_tiling_calculater.h"
#include "register/op_tiling.h"
#include "utils/convert_utils_base.h"
#include "utils/context/ms_context.h"
#include "runtime/device/kernel_runtime_manager.h"

namespace mindspore {
namespace device {
namespace ascend {
AiCoreExecutor::~AiCoreExecutor() {}
bool AiCoreExecutor::Execute() {
  if (stream_ == nullptr) {
    MS_LOG(ERROR) << "stream_ptr should not be nullptr.";
    return false;
  }
  MS_LOG(INFO) << "Start Execute node:" << cnode_ptr_->fullname_with_scope();
  rtL2Ctrl_t *l2ctrl = nullptr;
  auto args_size = static_cast<uint32_t>(UlongToUint(sizeof(void *)) * runtime_args_.size());
  if (RT_ERROR_NONE != rtKernelLaunch(stub_func_, block_dim_, runtime_args_.data(), args_size, l2ctrl, stream_)) {
    MS_LOG(ERROR) << "Call runtime rtKernelLaunch error.";
    return false;
  }
  MS_LOG(INFO) << "End Execute node:" << cnode_ptr_->fullname_with_scope();
  return true;
}

bool AiCoreExecutor::InferShape() {
  return false;
}

bool AiCoreExecutor::UpdateArgs() {
  ComputeTiling();

  if (!CopyTilingToDevice()) {
    MS_LOG(EXCEPTION) << "Copy tiling to device failed";
  }

  AllocateWorkspace();

  auto kernel_mod = AnfAlgo::GetKernelMod(cnode_ptr_);
  MS_EXCEPTION_IF_NULL(kernel_mod);

  AddressPtrList kernel_inputs;
  AddressPtrList kernel_workspaces;
  AddressPtrList kernel_outputs;
  KernelRuntime::GenLaunchArgs(*kernel_mod, cnode_ptr_, &kernel_inputs, &kernel_workspaces, &kernel_outputs);

  runtime_args_.clear();

  (void)std::transform(std::begin(kernel_inputs), std::end(kernel_inputs), std::back_inserter(runtime_args_),
                       [](const AddressPtr &input) -> void * { return input->addr; });
  (void)std::transform(std::begin(kernel_outputs), std::end(kernel_outputs), std::back_inserter(runtime_args_),
                       [](const AddressPtr &output) -> void * { return output->addr; });
  // Update workspace
  if (!workspace_.empty()) {
    (void)std::transform(std::begin(workspace_), std::end(workspace_), std::back_inserter(runtime_args_),
                         [](void *addr) -> void * { return addr; });
  }

  if (IsDynamicShape() && !tiling_data_.empty()) {
    runtime_args_.push_back(tiling_data_ptr_);
  }

  return false;
}

void AiCoreExecutor::ComputeTiling() {
  MS_EXCEPTION_IF_NULL(cnode_ptr_);
  MS_LOG(INFO) << "Start compute tiling of:" << cnode_ptr_->fullname_with_scope();
  optiling::OpRunInfo op_run_info;

  OpTilingCalculater::GetInstance().CalculateTiling(cnode_ptr_, NOT_NULL(&op_run_info));

  // TODO
  block_dim_ = op_run_info.block_dim;
  workspaces_size_ = op_run_info.workspaces;
  tiling_data_ = op_run_info.tiling_data.str();
}

void AiCoreExecutor::AllocateWorkspace() {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->device_id();
  auto runtime_instance = KernelRuntimeManager::Instance().GetSingleKernelRuntime(kAscendDevice, device_id);
  MS_EXCEPTION_IF_NULL(runtime_instance);

  for (auto size : workspaces_size_) {
    auto device_address = runtime_instance->MallocMem(MemType::kDynamicMem, size);
    workspace_.emplace_back((void *)device_address);
  }
}

bool AiCoreExecutor::CopyTilingToDevice() {
  if (tiling_data_.size() > op_para_size_) {
    MS_LOG(EXCEPTION) << "compute tiling size:" << tiling_data_.size() <<" larger than tbe build op_para_size:" << op_para_size_;
  }

  if (tiling_data_.empty()) {
    MS_LOG(INFO) << "tiling size is 0, skip rtMemcpyAsync";
    return true;
  }

  auto ret = rtMemcpyAsync(tiling_data_ptr_, tiling_data_.size(), tiling_data_.c_str(), tiling_data_.size(), RT_MEMCPY_HOST_TO_DEVICE_EX, stream_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "tiling rtMemcpyAsync failed, ret:" << ret;
  }
  return true;
}

bool AiCoreExecutor::IsDynamicShape() {
  return true;
}
}
}
}
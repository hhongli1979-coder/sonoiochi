/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "runtime/graph_scheduler/actor/remote_memory/mem_use_analyzer.h"

#include "runtime/graph_scheduler/actor/remote_memory/mem_counted_cache.h"
#include "runtime/device/res_manager/utils/utils.h"
#include "runtime/device/res_manager/hal_res_manager.h"
#include "runtime/graph_scheduler/pipeline/runtime_pipeline.h"

namespace mindspore {
namespace runtime {

std::vector<std::pair<KernelTensorPtr, size_t>> MemUseAnalyzer::GetKernelTensorUserInfo(KernelRunner *kernel_actor,
                                                                                        bool need_output) {
  std::vector<std::pair<KernelTensorPtr, size_t>> kernel_users_info;
  auto process_kernel_tensor = [this, &kernel_users_info](const KernelTensorPtr &kernel_tensor) {
    if (kernel_tensor == nullptr) {
      return;
    }
    auto iter = kernel_actor_info_.find(kernel_tensor);
    if (iter == kernel_actor_info_.end()) {
      // Constant value or param
      return;
    }
    auto &user_lists = iter->second.second;
    if (user_lists.empty()) {
      kernel_users_info.emplace_back(kernel_tensor, SIZE_MAX);
      return;
    }
    kernel_users_info.emplace_back(kernel_tensor, user_lists.front());
    user_lists.pop();
  };

  if (need_output) {
    for (const auto &output_kernel_tensor : kernel_actor->output_kernel_tensors()) {
      process_kernel_tensor(output_kernel_tensor);
    }
  } else {
    for (const auto &input_kernel_tensor : kernel_actor->input_kernel_tensors()) {
      process_kernel_tensor(input_kernel_tensor);
    }
  }
  return kernel_users_info;
}

void MemUseAnalyzer::UpdateCopyKernelTensors(const KernelTensorPtrPairList &kernel_tensors_pair) {}

void MemUseAnalyzer::InitGraphInfo(SuperKernelActor *super_actor) {
  super_actor_ = super_actor;
  const auto &kernel_actors = super_actor->kernel_actors();
  // TODO: init not include param and const value, need consider param
  for (size_t i = 0; i < kernel_actors.size(); ++i) {
    const auto &kernel_actor = kernel_actors[i];
    MS_LOG(ERROR) << "Process kernel: " << kernel_actor->kernel()->DebugString();
    if (kernel_actor == nullptr) {
      continue;
    }
    for (const auto &real_input : kernel_actor->input_kernel_tensors()) {
      if (real_input == nullptr) {
        continue;
      }
      auto iter = kernel_actor_info_.find(real_input);
      if (iter == kernel_actor_info_.end()) {
        MS_LOG(ERROR) << "Invalid input: " << real_input->ToString();
        continue;
      }
      // TODO: use multi times, need remove repeat user idx
      kernel_actor_info_[real_input].second.emplace(i);
    }
    for (const auto &real_output : kernel_actor->output_kernel_tensors()) {
      if (real_output == nullptr) {
        continue;
      }
      kernel_actor_info_[real_output] = {i, {}};
    }
  }
  MS_LOG(ERROR) << "Finish init graph info: " << kernel_actor_info_.size();
}

void MemUseAnalyzer::LaunchTaskBefore(KernelRunner *kernel_actor, const device::DeviceContext *device_context) {
  KernelTensorPtr real_output = kernel_actor->output_kernel_tensors()[0];
  auto idx = kernel_actor_info_[real_output].first;
  auto kernel_user_info = GetKernelTensorUserInfo(kernel_actor);
  // TODO: reset MCC buffer size
  MemCountedCache::GetInstance().CheckInputsAvailable(idx, kernel_user_info, device_context);
}

void MemUseAnalyzer::LaunchTaskAfter(KernelRunner *kernel_actor, const device::DeviceContext *device_context) {
  auto cnode = kernel_actor->kernel();
  auto stream_id = kernel_actor->get_stream();
  KernelTensorPtr real_output = kernel_actor->output_kernel_tensors()[0];
  auto idx = kernel_actor_info_[real_output].first;
  auto kernel_users_info = GetKernelTensorUserInfo(kernel_actor, true);
  std::function<void(void)> callback_func = [this, stream_id, kernel_users_info, device_context, cnode, idx]() {
    MS_LOG(ERROR) << "Execute kernel after: " << cnode->DebugString() << " , idx: " << idx;
    auto kernel_tensors_pair =
      MemCountedCache::GetInstance().ProcessOutput(device_context, stream_id, idx, kernel_users_info);
    UpdateCopyKernelTensors(kernel_tensors_pair);
  };
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device::ResKey res_key{device::GetDeviceTypeByName(device_name), device_id};
  auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  MS_EXCEPTION_IF_NULL(res_manager);
  auto callback_ret = res_manager->LaunchCallback(callback_func, stream_id, true);
  if (!callback_ret) {
    MS_LOG(ERROR) << "Async copy data callback launch fail.";
  }
}

void MemUseAnalyzer::ClearGraphInfo(SuperKernelActor *super_actor) {
  // TODO: when call this function
  // if (super_actor != super_actor_) {
  //   MS_LOG(EXCEPTION) << "Unmatched super actor";
  // }
  // super_actor_ = nullptr;
  // kernel_actor_info_.clear();
}
}  // namespace runtime
}  // namespace mindspore

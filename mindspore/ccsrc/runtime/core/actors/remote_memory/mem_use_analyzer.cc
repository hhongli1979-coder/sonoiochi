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

#include "runtime/core/actors/remote_memory/mem_use_analyzer.h"

#include "runtime/core/actors/remote_memory/mem_counted_cache.h"

namespace mindspore {
namespace runtime {

std::vector<std::pair<KernelTensorPtr, size_t>> MemUseAnalyzer::GetDeviceKernelTensorsInfo(
  size_t idx, const KernelTensorPtrList &kernel_tensors, bool need_pop_user) {
  std::vector<std::pair<KernelTensorPtr, size_t>> kernel_users_info;
  for (auto kernel_tensor : kernel_tensors) {
    if (kernel_tensor == nullptr) {
      continue;
    }
    auto iter = kernel_actor_info_.find(kernel_tensor);
    if (iter == kernel_actor_info_.end()) {
      // Constant value or param
      continue;
    }
    auto &user_lists = iter->second.second;
    auto new_kernel_tensor = kernel_tensor;
    auto it = tensors_copy_map_.find(new_kernel_tensor);
    while (it != tensors_copy_map_.end()) {
      new_kernel_tensor = it->second;
      it = tensors_copy_map_.find(new_kernel_tensor);
    }
    if (user_lists.empty()) {
      MS_LOG(ERROR) << "Input kernel tensor: " << new_kernel_tensor << " , next user idx: " << SIZE_MAX;
      kernel_users_info.emplace_back(new_kernel_tensor, SIZE_MAX);
      continue;
    }
    MS_LOG(ERROR) << "Input kernel tensor: " << new_kernel_tensor << " , next user idx: " << user_lists.front();
    while (user_lists.front() < idx) {
      user_lists.pop();
    }
    kernel_users_info.emplace_back(new_kernel_tensor, user_lists.front());
    if (need_pop_user) {
      user_lists.pop();
    }
  }
  return kernel_users_info;
}

std::vector<std::pair<KernelTensorPtr, size_t>> MemUseAnalyzer::GetKernelTensorUserInfo(size_t idx,
                                                                                        KernelRunner *kernel_actor,
                                                                                        bool need_output,
                                                                                        bool need_pop_user) {
  if (need_output) {
    return GetDeviceKernelTensorsInfo(idx, kernel_actor->output_kernel_tensors(), need_pop_user);
  }
  return GetDeviceKernelTensorsInfo(idx, kernel_actor->input_kernel_tensors(), need_pop_user);
}

void MemUseAnalyzer::UpdateCopyKernelTensors(const KernelTensorPtrPairList &kernel_tensors_pair) {
  for (auto tensor_pair : kernel_tensors_pair) {
    tensors_copy_map_[tensor_pair.first] = tensor_pair.second;
  }
}

void MemUseAnalyzer::RefreshInputKernelTensors(KernelRunner *kernel_actor) {
  auto input_kernel_tensors = kernel_actor->input_kernel_tensors();
  for (size_t index = 0; index < input_kernel_tensors.size(); ++index) {
    auto kernel_tensor = input_kernel_tensors[index];
    auto iter = tensors_copy_map_.find(kernel_tensor);
    if (iter == tensors_copy_map_.end()) {
      continue;
    }
    auto new_kernel_tensor = kernel_tensor;
    while (iter != tensors_copy_map_.end()) {
      new_kernel_tensor = iter->second;
      iter = tensors_copy_map_.find(new_kernel_tensor);
    }
    kernel_actor->SetInputDeviceTensor(new_kernel_tensor, index);
  }
}

void MemUseAnalyzer::InitGraphInfo(SuperKernelActor *super_actor, const device::DeviceContext *device_context) {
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
      iter->second.second.emplace(i);
    }
    for (const auto &real_output : kernel_actor->output_kernel_tensors()) {
      if (real_output == nullptr) {
        continue;
      }
      kernel_actor_info_[real_output] = {i, {}};
    }
  }
  max_idx_ = kernel_actors.size();
  MS_LOG(ERROR) << "GetDeviceType: " << device_context->GetDeviceType();
  device_context->device_res_manager_->CreateStream(&copy_out_stream_id_);
  device_context->device_res_manager_->CreateStream(&copy_in_stream_id_);
  MemCountedCache::GetInstance().SetCopyStreamId(copy_out_stream_id_, copy_in_stream_id_);
  std::string max_mem_size_str = common::GetEnv("MS_DEV_REMOTE_MEM_SLIDE_MAX_SIZE");
  int max_mem_size = 10;
  if (!max_mem_size_str.empty()) {
    max_mem_size = std::stoi(max_mem_size_str);
  }
  MemCountedCache::GetInstance().SetMaxMemSize(max_mem_size);
  MS_LOG(ERROR) << "Finish init graph info: " << kernel_actor_info_.size()
                << " , copy out stream id: " << copy_out_stream_id_ << " , copy in stream id: " << copy_in_stream_id_;

  // Process output kernel tensor
  auto graph_output = super_actor->graph()->output();
  MS_LOG(ERROR) << "Output: " << graph_output->DebugString();
  const auto &output_with_indexs = common::AnfAlgo::GetAllOutputWithIndex(graph_output);
  for (auto output : output_with_indexs) {
    auto kernel_tensor = AnfAlgo::GetOutputKernelTensor(output.first, output.second, false);
    MS_EXCEPTION_IF_NULL(kernel_tensor);
    MS_LOG(ERROR) << "Output kernel tensor: " << kernel_tensor->ToString();
    auto iter = kernel_actor_info_.find(kernel_tensor);
    if (iter == kernel_actor_info_.end()) {
      MS_LOG(ERROR) << "Invalid output: " << kernel_tensor->ToString();
    } else {
      iter->second.second.emplace(max_idx_);
    }
  }
}

void MemUseAnalyzer::LaunchTaskBefore(KernelRunner *kernel_actor, const device::DeviceContext *device_context) {
  MS_LOG(ERROR) << "Start launch task before: " << kernel_actor->kernel()->DebugString();
  if (kernel_actor->output_kernel_tensors().empty()) {
    MS_LOG(ERROR) << "kernel_actor->output_kernel_tensors() empty.";
    return;
  }
  KernelTensorPtr real_output = kernel_actor->output_kernel_tensors()[0];
  auto idx = kernel_actor_info_[real_output].first;
  auto kernel_user_info = GetKernelTensorUserInfo(idx, kernel_actor);
  if (!kernel_user_info.empty()) {
    MemCountedCache::GetInstance().CheckInputsAvailable(idx, kernel_user_info, device_context);
  }
  auto kernel_tensors_pair = MemCountedCache::GetInstance().CheckOutputsEnough(
    idx, GetKernelTensorUserInfo(idx, kernel_actor, true, false), device_context);
  UpdateCopyKernelTensors(kernel_tensors_pair);
  RefreshInputKernelTensors(kernel_actor);
  MS_LOG(ERROR) << "Finish launch task before: " << kernel_actor->kernel()->DebugString();
}

void MemUseAnalyzer::LaunchTaskAfter(KernelRunner *kernel_actor, const device::DeviceContext *device_context) {
  MS_LOG(ERROR) << "Start launch task after: " << kernel_actor->kernel()->DebugString();
  auto cnode = kernel_actor->kernel();
  auto stream_id = kernel_actor->get_stream();
  if (kernel_actor->output_kernel_tensors().empty()) {
    return;
  }
  KernelTensorPtr real_output = kernel_actor->output_kernel_tensors()[0];
  auto idx = kernel_actor_info_[real_output].first;
  auto kernel_users_info = GetKernelTensorUserInfo(idx, kernel_actor, true, true);
  auto kernel_tensors_pair =
    MemCountedCache::GetInstance().ProcessOutput(device_context, stream_id, idx, kernel_users_info);
  UpdateCopyKernelTensors(kernel_tensors_pair);
  if (idx == max_idx_ - 1) {
    MS_LOG(ERROR) << "Start processing output node.";
    // MUSTTODO: move in all output nodes
    ClearGraphInfo(device_context);
  }
  MS_LOG(ERROR) << "Finish launch task after: " << kernel_actor->kernel()->DebugString();
}

void MemUseAnalyzer::FreeKernelTensors(const KernelTensorPtrList &kernel_tensors) {
  auto src_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
    {device::DeviceType::kAscend, MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
  MS_EXCEPTION_IF_NULL(src_ctx);
  for (const auto &kernel_tensor : kernel_tensors) {
    auto iter = kernel_actor_info_.find(kernel_tensor);
    // Move-in data, free directly
    if (iter == kernel_actor_info_.end()) {
      auto src_addr = kernel_tensor->device_address();
      src_ctx->device_res_manager_->FreeMemory(src_addr.get());
    }
  }
}

void MemUseAnalyzer::ClearGraphInfo(const device::DeviceContext *device_context) {
  MS_LOG(ERROR) << "Clear graph info";
  kernel_actor_info_.clear();
  device_context->device_res_manager_->DestroyStream(copy_out_stream_id_);
  device_context->device_res_manager_->DestroyStream(copy_in_stream_id_);
}
}  // namespace runtime
}  // namespace mindspore

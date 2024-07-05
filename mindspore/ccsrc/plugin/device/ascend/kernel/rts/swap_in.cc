/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/rts/swap_in.h"

#include "include/common/utils/anfalgo.h"
#include "utils/heterogeneous_info_manager.h"
#include "runtime/device/gsm/swap_manager.h"
#include "transform/symbol/acl_rt_symbol.h"
#include "transform/symbol/symbol_utils.h"

namespace mindspore {
namespace kernel {

bool SwapIn::Init(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  if (!Swap::Init(anf_node)) {
    return false;
  }
  for (const auto swap_size : swap_size_) {
    output_size_list_.emplace_back(swap_size);
  }
  return true;
}

void SwapIn::FreeHostMem(KernelTensor *dst_tensor, void *host_ptr) {
  MS_EXCEPTION_IF_NULL(dst_tensor);
  auto swap_manager = GetSwapManager(dst_tensor);
  MS_EXCEPTION_IF_NULL(swap_manager);
  swap_manager->FreeHostMemory(host_ptr);
}

bool SwapIn::MemCpyH2D(void *host_ptr, const KernelTensor *dst_tensor, size_t swap_size, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  const auto device_ptr = dst_tensor->device_ptr();
  MS_EXCEPTION_IF_NULL(device_ptr);
  auto status = CALL_ASCEND_API(aclrtMemcpyAsync, device_ptr, swap_size, host_ptr, swap_size, ACL_MEMCPY_HOST_TO_DEVICE, stream_ptr);
  if (status != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "SwapInKernel aclrtMemcpyAsync failed! src ptr: " << host_ptr << ", dst ptr: " << device_ptr
                  << ", size: " << swap_size << ", stream: " << stream_ptr;
    return false;
  }
  return true;
}

bool SwapIn::SwapInTensor(KernelTensor *dst_tensor, size_t idx, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(dst_tensor);
  const auto swap_size = swap_size_[idx];
  const auto swap_key = swap_key_[idx];
  const auto swap_temporarily = swap_temporarily_[idx];
  if (dst_tensor->size() != swap_size) {
    MS_LOG(EXCEPTION) << "SwapInKernel swap size from node[" << swap_size << "] is not equal to output tensor size["
                      << dst_tensor->size() << "].";
  }
  MS_LOG(INFO) << "SwapInKernel swap in data size " << swap_size;

  // 1.Get host ptr
  const auto &info = HeterogeneousInfoManager::GetInstance().Get(swap_key);
  auto host_ptr = info->host_ptr_;
  MS_EXCEPTION_IF_NULL(host_ptr);

  // 2.Memory copy
  const auto ret = MemCpyH2D(host_ptr, dst_tensor, swap_size, stream_ptr);
  if (!ret) {
    MS_LOG(ERROR) << "SwapOutKernel launch failed.";
    return false;
  }

  // 3.Free host memory and update HeterogeneousInfo to manager if host memory is new allocated.
  if (swap_temporarily) {
    FreeHostMem(dst_tensor, host_ptr);
    info->host_ptr_ = nullptr;
    HeterogeneousInfoManager::GetInstance().Update(swap_key, info);
  }
  return true;
}

bool SwapIn::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                     const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (outputs.size() != swap_key_.size()) {
    MS_LOG(ERROR) << "SwapOutKernel the size of swap key[" << swap_key_.size()
                  << "] is not equal to the size of inputs[" << inputs.size() << "]";
    return false;
  }

  for(size_t idx = 0; idx < outputs.size(); ++idx) {
    if (!SwapInTensor(outputs[idx], idx, stream_ptr)) {
      return false;
    }
  }
  return true;
}
} // namespace mindspore
} // namespace kernel

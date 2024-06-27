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

#include "plugin/device/ascend/kernel/rts/swap_out.h"

#include "include/common/utils/anfalgo.h"
#include "utils/heterogeneous_info_manager.h"
#include "runtime/device/gsm/swap_manager.h"
#include "transform/symbol/acl_rt_symbol.h"
#include "transform/symbol/symbol_utils.h"

namespace mindspore {
namespace kernel {

bool SwapOut::Init(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  GetSwapKey(anf_node);
  GetSwapTemporarily(anf_node);
  if (swap_key_.size() != swap_temporarily_.size()) {
    MS_LOG(ERROR) << "SwapOutKernel " << anf_node->fullname_with_scope() << ": the size of swap key[" << swap_key_.size()
                  << "] is not equal to the size of swap temporarily[" << swap_temporarily_.size() << "]";
    return false;
  }
  return true;
}

void *SwapOut::MallocHostMem(KernelTensor *src_tensor) {
  MS_EXCEPTION_IF_NULL(src_tensor);
  auto swap_manager = GetSwapManager(src_tensor);
  MS_EXCEPTION_IF_NULL(swap_manager);
  return swap_manager->AllocHostMemory(src_tensor->size());
}

bool SwapOut::MemCpyD2H(KernelTensor *src_tensor, void *host_ptr, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  const auto src_ptr = src_tensor->device_ptr();
  MS_EXCEPTION_IF_NULL(src_ptr);
  const auto size = src_tensor->size();
  auto status = CALL_ASCEND_API(aclrtMemcpyAsync, host_ptr, size, src_ptr, size, ACL_MEMCPY_DEVICE_TO_HOST, stream_ptr);
  if (status != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "SwapOutKernel aclrtMemcpyAsync failed! src ptr: " << src_ptr << ", dst ptr: " << host_ptr
                  << ", size: " << size << ", stream: " << stream_ptr;
    return false;
  }
  return true;
}

bool SwapOut::SwapOutTensor(KernelTensor *src_tensor, size_t idx, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(src_tensor);
  MS_LOG(INFO) << "SwapOutKernel swap out data size " << src_tensor->size();
  const auto swap_key = swap_key_[idx];
  const auto swap_temporarily = swap_temporarily_[idx];
  // 1.Get host ptr: allocate new memory when temporarily, get persistent host ptr from HeterogeneousInfoManager;
  void *host_ptr = nullptr;
  if (swap_temporarily) {
    host_ptr = MallocHostMem(src_tensor);
  } else {
    const auto &info = HeterogeneousInfoManager::GetInstance().Get(swap_key);
    host_ptr = info->host_ptr_;
  }
  MS_EXCEPTION_IF_NULL(host_ptr);

  // 2.Memory copy
  const auto ret = MemCpyD2H(src_tensor, host_ptr, stream_ptr);
  if (!ret) {
    MS_LOG(ERROR) << "SwapOutKernel launch failed.";
    return false;
  }

  // 3.Update HeterogeneousInfo to manager if host memory is new allocated.
  if (swap_temporarily) {
    auto info = std::make_shared<HeterogeneousInfo>();
    info->host_ptr_ = host_ptr;
    HeterogeneousInfoManager::GetInstance().Update(swap_key, info);
  }
  return true;
}


bool SwapOut::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                     const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (inputs.size() != swap_key_.size()) {
    MS_LOG(ERROR) << "SwapOutKernel the size of swap key[" << swap_key_.size()
                  << "] is not equal to the size of inputs[" << inputs.size() << "]";
    return false;
  }

  for(size_t idx = 0; idx < inputs.size(); ++idx) {
    if (!SwapOutTensor(inputs[idx], idx, stream_ptr)) {
      return false;
    }
  }
  return true;
}
} // namespace mindspore
} // namespace kernel

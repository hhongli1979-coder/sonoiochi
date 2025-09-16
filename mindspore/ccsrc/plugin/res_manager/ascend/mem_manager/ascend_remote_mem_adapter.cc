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
#include "plugin/res_manager/ascend/mem_manager/ascend_remote_mem_adapter.h"
#include <map>
#include <vector>
#include <tuple>

#include "utils/convert_utils_base.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace {
constexpr uint64_t kUnifiedMemAlignSize = 2 * 1024 * 1024;  // 2Mb
}

size_t AscendRemoteMemAdapter::GetRoundUpAlignSize(size_t input_size) const {
  if (input_size == 0) {
    return kUnifiedMemAlignSize;
  }
  return ((input_size + kUnifiedMemAlignSize - 1) / kUnifiedMemAlignSize) * kUnifiedMemAlignSize;
}

size_t AscendRemoteMemAdapter::GetRoundDownAlignSize(size_t input_size) const {
  return (input_size / kUnifiedMemAlignSize) * kUnifiedMemAlignSize;
}

void *AscendRemoteMemAdapter::AllocUnifiedMem(size_t size) {
  uint8_t *ptr = nullptr;
  size_t align_size = GetRoundUpAlignSize(size);
  MS_LOG(INFO) << "Allocate unified virtual memory size:" << size;
  auto ret = CALL_ASCEND_API(halUvmAllocManaged, reinterpret_cast<void **>(&ptr), align_size);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Allocate unified virtual Memory address failed.";
    return nullptr;
  }
  MS_LOG(ERROR) << "Allocate unified virtual memory address:" << ptr;
  return ptr;
}

bool AscendRemoteMemAdapter::FreeUnifiedMem(const void *addr) {
  MS_EXCEPTION_IF_NULL(addr);
  MS_LOG(ERROR) << "Begin to free unified virtual memory address:" << addr;
  // auto ret = CALL_ASCEND_API(aclFreeMemManaged, addr);
  auto ret = CALL_ASCEND_API(halUvmFreeManaged, addr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "halUvmFreeManaged mem [" << addr << "] fail, ret[" << ret << "]";
    return false;
  }
  MS_LOG(ERROR) << "Free unified virtual memory address:" << addr;
  return true;
}

bool AscendRemoteMemAdapter::SetUvmAdvise(const void *addr, size_t size, bool remote) {
  MS_EXCEPTION_IF_NULL(addr);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  uint32_t device_id = remote ? UVM_HOST_ID : ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  memManagedLocation location = {0, device_id};
  auto ret = CALL_ASCEND_API(halUvmMemAdvise, addr, size, ALLOC_PHY, location);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "halUvmMemAdvise mem [" << addr << "] fail, ret[" << ret << "], Please Check!";
    return false;
  }
  MS_LOG(INFO) << "Set unified memory advise, addr: " << addr << ", size: " << size << ", device_id: " << device_id;
  return true;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

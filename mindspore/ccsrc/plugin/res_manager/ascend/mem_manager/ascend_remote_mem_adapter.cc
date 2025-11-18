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

#define ACL_DEVICE_NO_MEM -12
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
  void *ptr = nullptr;
  size_t align_size = GetRoundUpAlignSize(size);
  MS_LOG(INFO) << "Allocate unified virtual memory size:" << size;
  auto ret = CALL_ASCEND_API(halUvmAllocManaged, &ptr, align_size);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Allocate unified virtual Memory address failed.";
    return nullptr;
  }
  return ptr;
}

bool AscendRemoteMemAdapter::FreeUnifiedMem(const void *addr) {
  MS_EXCEPTION_IF_NULL(addr);
  MS_LOG(ERROR) << "Begin to free unified virtual memory address:" << addr;
  auto ret = CALL_ASCEND_API(halUvmFreeManaged, addr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "halUvmFreeManaged mem [" << addr << "] fail, ret[" << ret << "]";
    return false;
  }
  return true;
}

void AscendRemoteMemAdapter::GetUvmQueryInfo(const void *addr, uvm_query_info *info) {
  MS_EXCEPTION_IF_NULL(addr);
  MS_EXCEPTION_IF_NULL(info);
  auto ret = CALL_ASCEND_API(halUvmMemQuery, addr, info);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call halUvmMemQuery for uvm [" << addr << "] fail, ret[" << ret << "]";
  }
}

bool AscendRemoteMemAdapter::SetUvmAdvise(const void *addr, size_t size, bool remote) {
  MS_EXCEPTION_IF_NULL(addr);
  uvm_query_info info;
  GetUvmQueryInfo(addr, &info);
  if (info.mapped_num != 0) {
    MS_LOG(WARNING) << "Uvm[" << addr << "] has allocated physical memory already!";
    return true;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  uint32_t device_id = remote ? UVM_HOST_ID : ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  memManagedLocation location = {0, device_id};
  auto ret = CALL_ASCEND_API(halUvmMemAdvise, addr, size, ALLOC_PHY, location);
  if (ret == ACL_DEVICE_NO_MEM) {
    MS_LOG(EXCEPTION) << "Out of Memory!!! addr [" << addr << "] request memory size:" << size << ". Please Check!";
  }
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "halUvmMemAdvise mem [" << addr << "] fail, ret[" << ret << "], Please Check!";
    return false;
  }
  MS_LOG(INFO) << "Set unified memory advise, addr: " << addr << ", size: " << size << ", device_id: " << device_id;
  return true;
}

void AscendRemoteMemAdapter::FlushPhyMem(uint32_t device_id, void *addr, size_t size) {
  MS_EXCEPTION_IF_NULL(addr);
  MS_LOG(INFO) << "Begin to Flush Physical address for uvm:" << addr << ", device_id: " << device_id;
  auto ret = CALL_ASCEND_API(halUvmFreePhyMem, addr, device_id, size);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "halUvmFreePhyMem mem [" << addr << "] fail, ret[" << ret << "], Please Check!";
  }
}

bool AscendRemoteMemAdapter::ReleasePhyMem(void *addr, size_t size) {
  MS_EXCEPTION_IF_NULL(addr);
  MS_LOG(INFO) << "Begin to Release Physical address for uvm:" << addr << ", size: " << size;
  uvm_query_info info;
  GetUvmQueryInfo(addr, &info);
  if (info.mapped_num == 0) {
    MS_LOG(INFO) << "Uvm[" << addr << "] has not allocated physical memory!";
    return true;
  }
  if (!info.is_readmostly && info.mapped_ids[0] != UVM_HOST_ID) {
    MS_LOG(INFO) << "Uvm[" << addr << "] is readmostly, skip release physical memory!";
    memManagedLocation remote_loc = {0, UVM_HOST_ID};
    auto ret = CALL_ASCEND_API(halUvmPrefetch, addr, size, default_location, remote_loc);
    if (ret != ACL_SUCCESS) {
      MS_LOG(EXCEPTION) << "halUvmPrefetch mem [" << addr << "] fail, ret[" << ret << "], Please Check!";
    }
    return true;
  }
  for (int i = 0; i < info.mapped_num; ++i) {
    if (info.mapped_ids[i] == UVM_HOST_ID) {
      continue;
    }
    FlushPhyMem(info.mapped_ids[i], addr, size);
  }
  return true;
}

}  // namespace ascend
}  // namespace device
}  // namespace mindspore

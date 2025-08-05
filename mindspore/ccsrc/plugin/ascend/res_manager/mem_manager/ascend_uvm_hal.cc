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

#include "ascend_uvm_hal.h"
#include <memory>
#include <string>
#include "acl/acl_rt.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_rt_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/symbol_utils.h"
#include "include/common/debug/common.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace {
constexpr int kRemoteNumaId = 0;
}  // namespace

AscendUvmHal &AscendUvmHal::GetInstance() {
  static AscendUvmHal instance;
  return instance;
}

void AscendUvmHal::SyncStream(void *stream_ptr) const {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  const auto sync_status = CALL_ASCEND_API(aclrtSynchronizeStreamWithTimeout, stream_ptr, -1);
  if (sync_status != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Failed to synchronize stream, ret: " << sync_status;
  }
}

void AscendUvmHal::WaitUpdateFinished(int32_t dst_device, void *addr, void *stream_ptr) const {
  MS_EXCEPTION_IF_NULL(addr);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // Uncomment when the HDK interface is complete.
  /*
  memManagedLocation dst_loc = {0, dst_device};
  MS_LOG(INFO) << "Wait prefetch to device[" << dst_device << "] finished.";
  auto ret = CALL_ASCEND_API(halUvmWaitPrefetchFinished, addr, dst_loc, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Failed to wait UVM prefetch finished, ret: " << ret;
  }
  */
  return;
}

void AscendUvmHal::WaitMemCpyFinished(int32_t dst_device, void *addr, void *stream_ptr) const {
  MS_EXCEPTION_IF_NULL(addr);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // Uncomment when the HDK interface is complete.
  /*
  memManagedLocation dst_loc = {0, dst_device};
  MS_LOG(INFO) << "Wait memcpy to device[" << dst_device << "] finished.";
  auto ret = CALL_ASCEND_API(halUvmWaitMemcpyAsyncFinished, addr, dst_loc, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Failed to wait UVM memcpy finished, ret: " << ret;
  }
  SyncStream(stream_ptr);
  */
  return;
}

void AscendUvmHal::QueryUvmInfo(void *addr, uvm_query_info *info) const {
  MS_EXCEPTION_IF_NULL(addr);
  // Uncomment when the HDK interface is complete.
  /*
  uvm_query_info unv_info;
  auto ret = CALL_ASCEND_API(halUvmMemQuery, addr, &unv_info);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Failed to query UVM memory info, ret: " << ret;
  }
  *info = unv_info;
  */
  return;
}

void AscendUvmHal::SetUvmReadMostly(void *addr, size_t size) const {
  // Uncomment when the HDK interface is complete.
  /*
  uvm_query_info uvm_info;
  QueryUvmInfo(addr, &uvm_info);
  if (uvm_info.is_readmostly) {
    MS_LOG(INFO) << "UVM memory type is read mostly, addr: " << addr;
    return;
  }
  MS_EXCEPTION_IF_NULL(addr);
  auto ret = CALL_ASCEND_API(halUvmMemAdvise, addr, size, READ_MOSTLY, default_location);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Failed to call halUvmMemAdvise, ret: " << ret;
  }
  */
  return;
}

bool AscendUvmHal::UpdateDeviceToRemote(int32_t device_id, void *addr, size_t size, void *stream_ptr, size_t offset,
                                        bool sync) const {
  MS_LOG(INFO) << "try to fetch tensor from device to remote memory.";
  MS_EXCEPTION_IF_NULL(addr);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // Uncomment when the HDK interface is complete.
  /*
  // Set UVM memory read mostly first.
  (void)SetUvmReadMostly(addr, size);
  if (!HasDeviceMem(device_id, addr)) {
    MS_LOG(ERROR) << "Uvm '" << addr << "' haven't allocated physical memory in device[" << device_id << "] yet.";
    return false;
  }

  if (IsUpdating(UVM_HOST_ID, addr, size) || HasDeviceMem(UVM_HOST_ID, addr)) {
    MS_LOG(INFO) << "Uvm '" << addr << "' is updating to remote or have allocated physical memory in host yet.";
    return true;
  }

  memManagedLocation src_loc = {0, device_id};
  memManagedLocation dst_loc = {kRemoteNumaId, UVM_HOST_ID};
  auto ret =
    CALL_ASCEND_API(halUvmPrefetchAsync, static_cast<uint8_t *>(addr) + offset, size, src_loc, dst_loc, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Call halUvmPrefetchAsync failed, ret: " << ret;
    return false;
  }
  // Wait for prefetch to complete
  if (sync) {
    WaitUpdateFinished(UVM_HOST_ID, addr, stream_ptr);
  }
  return true;
  */
  return true;
}

bool AscendUvmHal::UpdateRemoteToDevice(int32_t device_id, void *addr, size_t size, void *stream_ptr, size_t offset,
                                        bool sync) const {
  MS_LOG(INFO) << "try to fetch tensor from remote memory to device.";
  MS_EXCEPTION_IF_NULL(addr);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // Uncomment when the HDK interface is complete.
  /*
  // Set UVM memory read mostly first.
  (void)SetUvmReadMostly(addr, size);
  if (HasDeviceMem(device_id, addr) || IsUpdating(device_id, addr, size)) {
    MS_LOG(INFO) << "Uvm '" << addr << "'is updating to device[" << device_id
                 << "] or  have allocated physical memory in device[" << device_id << "] yet.";
    return true;
  }

  memManagedLocation src_loc = {kRemoteNumaId, UVM_HOST_ID};
  memManagedLocation dst_loc = {0, device_id};
  auto ret =
    CALL_ASCEND_API(halUvmPrefetchAsync, static_cast<uint8_t *>(addr) + offset, size, src_loc, dst_loc, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Call halUvmPrefetchAsync failed, ret: " << ret;
    return false;
  }
  if (sync) {
    // Wait for prefetch to complete
    WaitUpdateFinished(device_id, addr, stream_ptr);
  }
  */
  return true;
}

bool AscendUvmHal::HasDeviceMem(int32_t device_id, void *addr) const {
  MS_EXCEPTION_IF_NULL(addr);
  // Uncomment when the HDK interface is complete.
  /*
  uvm_query_info query_info;
  QueryUvmInfo(addr, &query_info);

  for (int i = 0; i < query_info.mapped_num; ++i) {
    if (query_info.mapped_ids[i] == device_id) {
      return (query_info.pa != 0);
    }
  }
  return false;
  */
  return true;
}

bool AscendUvmHal::IsUpdating(int32_t device_id, void *addr, size_t size) const {
  MS_EXCEPTION_IF_NULL(addr);
  // Uncomment when the HDK interface is complete.
  /*
  bool is_updating = false;
  memManagedLocation location = {0, device_id};
  auto ret = CALL_ASCEND_API(halUvmIsPrefetching, addr, size, location, &is_updating);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Failed to call halUvmIsPrefetching, ret: " << ret;
  }
  return is_updating;
  */
  return true;
}

bool AscendUvmHal::DetachDevice(int32_t device_id, void *addr, size_t size, bool sync, void *stream_ptr) const {
  MS_LOG(INFO) << "try to detach device address.";
  MS_EXCEPTION_IF_NULL(addr);
  // Uncomment when the HDK interface is complete.
  /*
  if (!HasDeviceMem(device_id, addr)) {
    MS_LOG(ERROR) << "Uvm '" << addr << "' haven't allocated physical memory in device[" << device_id << "] yet.";
    return false;
  }

  if (sync) {
    auto ret = CALL_ASCEND_API(halUvmFreePhyMem, addr, device_id, size);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Failed to free physical memory of Uvm '" << addr << "' in device[" << device_id << "], "
                    << "ret = " << ret << ".";
      return false;
    }
    return true;
  }

  // try to detach device memory async
  auto ret = CALL_ASCEND_API(halUvmFreePhyMemAsync, addr, size, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Failed to call halUvmFreePhyMemAsync, ret = " << ret << ".";
    return false;
  }
  */
  return true;
}

bool AscendUvmHal::CopyHostToRemote(void *src_addr, void *dst_addr, size_t size, void *stream_ptr, size_t offset,
                                    bool sync) const {
  MS_LOG(INFO) << "try to copy host memory to remote memory.";
  // Uncomment when the HDK interface is complete.
  /*
  MS_EXCEPTION_IF_NULL(src_addr);
  MS_EXCEPTION_IF_NULL(dst_addr);
  MS_EXCEPTION_IF_NULL(stream_ptr);

  memManagedLocation host_loc = {0, UVM_HOST_ID};
  memManagedLocation remote_loc = {kRemoteNumaId, UVM_HOST_ID};
  auto ret = CALL_ASCEND_API(halUvmMemcpyAsync, dst_addr, static_cast<uint8_t *>(src_addr) + offset, size, remote_loc,
                             host_loc, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Call halUvmMemcpyAsync host to remote failed, ret: " << ret;
    return false;
  }

  if (sync) {
    WaitMemCpyFinished(UVM_HOST_ID, dst_addr, stream_ptr);
  }
  */
  return true;
}

bool AscendUvmHal::CopyRemoteToHost(void *src_addr, void *dst_addr, size_t size, void *stream_ptr, size_t offset,
                                    bool sync) const {
  MS_LOG(INFO) << "try to copy remote memory to host memory.";
  MS_EXCEPTION_IF_NULL(src_addr);
  MS_EXCEPTION_IF_NULL(dst_addr);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // Uncomment when the HDK interface is complete.
  /*
  memManagedLocation host_loc = {0, UVM_HOST_ID};
  memManagedLocation remote_loc = {kRemoteNumaId, UVM_HOST_ID};
  auto ret = CALL_ASCEND_API(halUvmMemcpyAsync, dst_addr, static_cast<uint8_t *>(src_addr) + offset, size, host_loc,
                             remote_loc, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Call halUvmMemcpyAsync remote to host failed, ret: " << ret;
    return false;
  }

  if (sync) {
    WaitMemCpyFinished(UVM_HOST_ID, dst_addr, stream_ptr);
  }
  */
  return true;
}

void AscendUvmHal::InplaceCopy(void *dst_addr, void *src_addr, size_t size, void *stream_ptr, size_t offset) const {
  MS_LOG(INFO) << "Do memory_copy, dst_addr: " << dst_addr << ", src_addr: " << src_addr << ", size: " << size;
  MS_EXCEPTION_IF_NULL(src_addr);
  MS_EXCEPTION_IF_NULL(dst_addr);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // Uncomment when the HDK interface is complete
  /*
  memManagedLocation default_location = {0, UVM_HOST_ID};
  auto ret = CALL_ASCEND_API(halUvmMemcpyAsync, dst_addr, static_cast<uint8_t *>(src_addr) + offset, size,
                             default_location, default_location, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "Call halUvmMemcpyAsync failed, ret: " << ret;
  }
  WaitMemCpyFinished(-1, dst_addr, stream_ptr);
  */
  return;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
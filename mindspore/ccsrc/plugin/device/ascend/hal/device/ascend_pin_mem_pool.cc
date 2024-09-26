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

#include "plugin/device/ascend/hal/device/ascend_pin_mem_pool.h"

#include "utils/ms_context.h"
#include "utils/log_adapter.h"
#include "include/common/utils/utils.h"
#include "runtime/device/kernel_runtime_manager.h"
#include "transform/symbol/acl_rt_symbol.h"
#include "transform/symbol/hal_symbol.h"
#include "transform/symbol/symbol_utils.h"
#include "driver/ascend_hal_define.h"

namespace mindspore {
namespace device {
namespace ascend {
AscendPinMemPool::AscendPinMemPool() {
  if (pinned_mem_) {
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    device_id_ = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    runtime_instance_ = device::KernelRuntimeManager::Instance().GetKernelRuntime(kAscendDevice, device_id_);
    MS_EXCEPTION_IF_NULL(runtime_instance_);
  }
}

AscendPinMemPool &AscendPinMemPool::GetInstance() {
  static AscendPinMemPool instance{};
  return instance;
}

void AscendPinMemPool::PinnedMemAlloc(DeviceMemPtr *addr, size_t alloc_size) {
  runtime_instance_->SetContext();
  aclError rt_ret = CALL_ASCEND_API(aclrtMallocHost, addr, alloc_size);
  if ((rt_ret != ACL_SUCCESS) || (*addr == nullptr)) {
    MS_LOG(ERROR) << "PinMemPool aclrtMallocHost failed.";
    return;
  }
  MS_LOG(INFO) << "Enable pinned memory success addr:" << *addr << " size:" << alloc_size;
}

bool AscendPinMemPool::FreeDeviceMem(const DeviceMemPtr &addr) {
  MS_EXCEPTION_IF_NULL(addr);
  auto addr_to_free = addr;
  auto iter = align_records_.find(addr);
  if (iter != align_records_.end()) {
    addr_to_free = iter->second;
  }
  if (pinned_mem_) {
    (void)CALL_ASCEND_API(aclrtFreeHost, addr_to_free);
  } else {
    free(addr_to_free);
  }
  return true;
}

void AscendPinMemPool::RegisterPinnedMem(void *addr, size_t size) {
  void *mapped_addr = nullptr;
  const auto ret = CALL_ASCEND_API(halHostRegister, addr, size, HOST_MEM_MAP_DMA, device_id_, &mapped_addr);
  if (ret != DRV_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call halHostRegister HOST_MEM_MAP_DMA failed, host ptr: " << addr << ", size: " << size
                  << ", device id:" << device_id_ << ", mapped addr: " << mapped_addr;
  }
  MS_LOG(INFO) << "Call halHostRegister HOST_MEM_MAP_DMA success, host ptr: " << addr << ", size: " << size
               << ", device id:" << device_id_ << ", mapped addr: " << mapped_addr;
}

void AscendPinMemPool::UnRegisterPinnedMem(void *addr) {
  const auto ret = CALL_ASCEND_API(halHostUnregister, addr, device_id_);
  if (ret != DRV_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Call halHostUnregister failed, host ptr: " << addr << ", device id:" << device_id_;
  }
  MS_LOG(INFO) << "Call halHostUnregister success, host ptr: " << addr << ", device id:" << device_id_;
}


}  // namespace ascend
}  // namespace device
}  // namespace mindspore

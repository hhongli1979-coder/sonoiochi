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
#include "frontend/ir/storage_base.h"
#include <utility>
#include "include/common/pybind_api/api_register.h"
#include "runtime/device/res_manager/utils/utils.h"
#include "runtime/device/res_manager/hal_res_manager.h"
#include "runtime/hardware/device_context_manager.h"
#include "runtime/pipeline/pipeline.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/include/backend/mem_reuse/mem_tracker.h"

namespace mindspore {
namespace hal {
StorageBase::~StorageBase() {
  host_data_ = nullptr;
  device_data_ = nullptr;
}

uintptr_t StorageBase::DataPtr() {
  if (device_data_ != nullptr) {
    auto *data_ptr = device_data_->GetMutablePtr();
    return reinterpret_cast<uintptr_t>(data_ptr);
  }

  if (host_data_ != nullptr) {
    auto *data_ptr = host_data_->const_data();
    return reinterpret_cast<uintptr_t>(data_ptr);
  }
  return reinterpret_cast<uintptr_t>(nullptr);
}

void StorageBase::InplaceReSize(size_t size) {
  if (device_data_ != nullptr) {
    if (size == 0) {
      device_data_->ClearDeviceMemory();
      return;
    }

    auto address_comm = device_data_->address_common();
    device::ResKey res_key{device::GetDeviceTypeByName(address_comm->device_name_), address_comm->device_id_};
    auto res_manager = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
    MS_EXCEPTION_IF_NULL(res_manager);
    void *device_ptr = nullptr;
    device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddTask, "ResizeStorage", "ResizeStorage", "");
    device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddMemInfo, "ResizeStorage", memory::mem_pool::MemType::kOther,
                                                    size, device_data_.get());
    device_ptr = res_manager->AllocateMemory(size, address_comm->stream_id_);
    if (!device_ptr) {
      return;
    }
    device_data_->set_ptr(device_ptr);
    device_data_->set_from_mem_pool(true);
    static std::string name = "Alloc memory";
    device_data_->IncreaseNewRefCount(name);
    return;
  }

  if (host_data_ != nullptr) {
    MS_LOG(EXCEPTION) << "The current Storage does not yet support resize for CPU";
  }
}

size_t StorageBase::NBytes() {
  if (device_data_ != nullptr) {
    if (device_data_->GetPtr() == nullptr) {
      return 0;
    }
    return device_data_->GetSize();
  }

  if (host_data_ != nullptr) {
    return host_data_->nbytes();
  }
  return 0;
}

void StorageBase::InplaceCopy(const StorageBasePtr &src, bool non_blocking) {
  if (non_blocking == true) {
    MS_LOG(WARNING) << "The current Storage does not yet support non-blocking copy.";
  }
  runtime::Pipeline::Get().WaitAll();
  if (device_data_ != nullptr && src->device_data_ != nullptr) {
    auto address_comm = device_data_->address_common();
    auto device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
      {address_comm->device_name_, address_comm->device_id_});
    MS_EXCEPTION_IF_NULL(device_context);
    device_context->Initialize();
    if (!device_context->GetKernelExecutor(false)->ExecuteKernelTask(
      runtime::KernelTaskType::kCOPY_TASK, {device_data_, src->device_data_}, {}, address_comm->stream_id_)) {
        MS_LOG(EXCEPTION) << "ExecuteKernelTask failed, task_type: " << runtime::KernelTaskType::kCOPY_TASK;
    }
    runtime::Pipeline::Get().WaitForward();
    auto &controller = device::HalResManager::GetInstance().GetMultiStreamController(device_context->DeviceName());
    controller->Refresh();
    (void)controller->SyncStream(address_comm->stream_id_);
    return;
  }

  MS_LOG(EXCEPTION) << "The current Storage does not yet support CPU copy";
  return;
}

std::string StorageBase::device() {
  if (device_data_ != nullptr) {
    return device_data_->device_name();
  }

  if (host_data_ != nullptr) {
    return "cpu";
  }

  return "";
}
}  // namespace hal
}  // namespace mindspore

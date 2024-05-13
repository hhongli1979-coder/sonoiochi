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

#include "runtime/device/loadable_utils.h"
#include "include/common/utils/offload_context.h"
#include "utils/file_utils.h"

namespace mindspore {
namespace device {
namespace {
constexpr size_t kFileAlignSize = 512;
constexpr char kSwapFileSuffix[] = ".data";

size_t GetFileAlignSize(size_t size) { return (size + kFileAlignSize - 1) / kFileAlignSize * kFileAlignSize; }

std::string GetSwapFileName(uint32_t device_id) {
  static size_t swap_file_index = 0;
  std::string file_dir;
  const auto &offload_context = OffloadContext::GetInstance();
  if (offload_context != nullptr) {
    const auto real_dir = FileUtils::GetRealPath(offload_context->offload_path().c_str());
    if (!real_dir.has_value()) {
      MS_LOG(EXCEPTION) << "Invalid offload path[" << offload_context->offload_path()
                        << "]. Please check offload_path configuration.";
    }
    file_dir = real_dir.value() + "/";
  }
  return file_dir + std::to_string(device_id) + "_" + std::to_string(swap_file_index++) + "_" +
         std::to_string(Common::GetTimeStamp()) + kSwapFileSuffix;
}
}  // namespace

bool LoadableUtils::Load(DeviceAddress *device_address, size_t stream_id) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(device_address->loadable_device_address());
  auto loadable_device_address = device_address->loadable_device_address();
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  if (!loadable_device_address->mem_offloaded()) {
    MS_LOG(DEBUG) << "Trying to load a loaded AscendDeviceAddress.";
    return true;
  }
  MS_EXCEPTION_IF_NULL(loadable_device_address->offload_ptr());
  auto device_context = GetDeviceContext(device_address);
  MS_EXCEPTION_IF_NULL(device_context);
  if (device_address->GetMutablePtr() == nullptr &&
      !device_context->device_res_manager_->AllocateMemory(device_address)) {
    MS_LOG(EXCEPTION) << "Alloc memory for loading failed, size: " << device_address->GetSize() << ".";
  }
  MS_EXCEPTION_IF_NULL(device_address->GetMutablePtr());
  if (!device_address->AsyncHostToDevice({}, device_address->GetSize(), kTypeUnknown,
                                         loadable_device_address->offload_ptr(), stream_id)) {
    return false;
  }
  device_context->device_res_manager_->FreeOffloadMemory(loadable_device_address->offload_ptr());
  loadable_device_address->set_offload_ptr(nullptr);
  loadable_device_address->set_mem_offloaded(false);
  return true;
}

bool LoadableUtils::MoveTo(const DeviceAddress *device_address, mindspore::device::StorageType dst, bool async,
                           size_t stream_id) {
  MS_EXCEPTION_IF_NULL(device_address);
  auto loadable_device_address = device_address->loadable_device_address();
  auto status_in_device =
    loadable_device_address == nullptr || loadable_device_address->status() == DeviceAddressStatus::kInDevice;
  bool ret = Wait(device_address);
  if (!ret) {
    MS_LOG(WARNING) << "Wait swapping DeviceAddress failed. Status InDevice: " << status_in_device;
    return false;
  }
  if (status_in_device && device_address->GetPtr() == nullptr) {
    MS_LOG(INFO) << "Skip move empty device address.";
    return true;
  }
  if (dst == StorageType::kDevice) {
    if (!MoveToDevice(device_address, async, stream_id)) {
      MS_LOG(WARNING) << "Move data to device failed.";
      return false;
    }
  } else if (dst == StorageType::kHost) {
    if (!MoveToHost(device_address, async, stream_id)) {
      MS_LOG(WARNING) << "Move data to host failed.";
      return false;
    }
  } else if (dst == StorageType::kFile) {
    if (!MoveToFile(device_address, async, stream_id)) {
      MS_LOG(WARNING) << "Move data to file failed.";
      return false;
    }
  }
  return true;
}

bool LoadableUtils::MoveToHost(const DeviceAddress *device_address, bool async, size_t stream_id) {
  MS_EXCEPTION_IF_NULL(device_address);
  if (device_address->loadable_device_address() == nullptr) {
    device_address->set_loadable_device_address(std::make_shared<LoadableDeviceAddress>());
  }
  auto loadable_device_address = device_address->loadable_device_address();
  const auto device_context = GetDeviceContext(device_address);
  MS_EXCEPTION_IF_NULL(device_context);
  const auto swap_manager = device_context->device_res_manager_->swap_manager();
  MS_EXCEPTION_IF_NULL(swap_manager);
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  auto &loadable_storage_info = loadable_device_address->loadable_storage_info();
  if (loadable_storage_info.host_ptr_ == nullptr || loadable_storage_info.host_ptr_mutable_) {
    loadable_storage_info.host_ptr_ = swap_manager->AllocHostMemory(GetFileAlignSize(device_address->GetSize()));
    if (loadable_storage_info.host_ptr_ == nullptr) {
      MS_LOG(WARNING) << "Allocating host memory failed, size: " << device_address->GetSize();
      return false;
    }
  }
  if (loadable_device_address->status() == DeviceAddressStatus::kInFile) {
    if (!CopyFileToHost(device_address, loadable_storage_info.host_ptr_, loadable_storage_info.file_name_,
                        device_address->GetSize(), async)) {
      MS_LOG(WARNING) << "Copy data from file to host failed.";
      return false;
    }
    if (async) {
      swap_manager->AddSwappingTensor(device_address);
      loadable_device_address->set_status(DeviceAddressStatus::kInFileToHost);
    } else {
      if (loadable_storage_info.file_name_mutable_) {
        (void)swap_manager->DeleteFile(loadable_storage_info.file_name_);
        loadable_storage_info.file_name_ = "";
      }
      loadable_device_address->set_status(DeviceAddressStatus::kInHost);
    }
  } else {
    if (!device_address->CopyDeviceToHost(loadable_storage_info.host_ptr_, device_address->GetMutablePtr(),
                                          device_address->GetSize(), async, stream_id)) {
      MS_LOG(WARNING) << "Copy data from device to host failed.";
      return false;
    }
    if (async) {
      swap_manager->AddSwappingTensor(device_address);
      loadable_device_address->set_status(DeviceAddressStatus::kInDeviceToHost);
    } else {
      swap_manager->FreeDeviceMemory(device_address->GetMutablePtr());
      device_address->SetDevicePtr(nullptr);
      loadable_device_address->set_status(DeviceAddressStatus::kInHost);
    }
  }
  return true;
}

bool LoadableUtils::MoveToDevice(const DeviceAddress *device_address, bool async, size_t stream_id) {
  MS_EXCEPTION_IF_NULL(device_address);
  auto loadable_device_address = device_address->loadable_device_address();
  if (loadable_device_address == nullptr) {
    return true;
  }
  auto status = loadable_device_address->status();
  if (status == DeviceAddressStatus::kInDevice) {
    return true;
  }
  const auto device_context = GetDeviceContext(device_address);
  MS_EXCEPTION_IF_NULL(device_context);
  const auto swap_manager = device_context->device_res_manager_->swap_manager();
  MS_EXCEPTION_IF_NULL(swap_manager);
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  if (status == DeviceAddressStatus::kInFile) {
#if defined(RT_MEMORY_P2PDMA)
    if (device_address->GetMutablePtr() == nullptr) {
      device_address->SetDevicePtr(swap_manager->AllocDeviceMemory(device_address->GetSize(), stream_id));
    }
    MS_EXCEPTION_IF_NULL(device_address->GetMutablePtr());
    auto storage_info = loadable_device_address->loadable_storage_info();
    if (device_address->FileToDeviceDirectly(device_address->GetMutablePtr(), device_address->GetSize(),
                                             storage_info.file_name_, stream_id)) {
      if (storage_info.file_name_mutable_ && !storage_info.file_name_.empty()) {
        (void)swap_manager->DeleteFile(storage_info.file_name_);
        storage_info.file_name_ = "";
      }
      if (storage_info.host_ptr_mutable_) {
        swap_manager->FreeHostMemory(storage_info.host_ptr_);
        storage_info.host_ptr_ = nullptr;
      }
      loadable_device_address->set_status(DeviceAddressStatus::kInDevice);
      return true;
    }
#endif
    if (!MoveToHost(device_address, false, stream_id)) {
      return false;
    }
  }
  if (device_address->GetMutablePtr() == nullptr) {
    device_address->SetDevicePtr(swap_manager->AllocDeviceMemory(device_address->GetSize(), stream_id));
    if (device_address->GetMutablePtr() == nullptr) {
      MS_LOG(WARNING) << "Allocating device memory failed, size: " << device_address->GetSize();
      return false;
    }
  }
  auto &loadable_storage_info = loadable_device_address->loadable_storage_info();
  if (!device_address->CopyHostToDevice(device_address->GetMutablePtr(), loadable_storage_info.host_ptr_,
                                        device_address->GetSize(), async, stream_id)) {
    MS_LOG(WARNING) << "Copy data from host to device failed.";
    return false;
  }
  if (async) {
    swap_manager->AddSwappingTensor(device_address);
    loadable_device_address->set_status(DeviceAddressStatus::kInHostToDevice);
  } else {
    if (loadable_storage_info.host_ptr_mutable_) {
      swap_manager->FreeHostMemory(loadable_storage_info.host_ptr_);
      loadable_storage_info.host_ptr_ = nullptr;
    }
    loadable_device_address->set_status(DeviceAddressStatus::kInDevice);
  }
  return true;
}

bool LoadableUtils::MoveToFile(const DeviceAddress *device_address, bool async, size_t stream_id) {
  MS_EXCEPTION_IF_NULL(device_address);
  if (device_address->loadable_device_address() == nullptr) {
    device_address->set_loadable_device_address(std::make_shared<LoadableDeviceAddress>());
  }
  auto loadable_device_address = device_address->loadable_device_address();
  auto status = loadable_device_address->status();
  if (status == DeviceAddressStatus::kInFile) {
    return true;
  }
  const auto device_context = GetDeviceContext(device_address);
  MS_EXCEPTION_IF_NULL(device_context);
  const auto swap_manager = device_context->device_res_manager_->swap_manager();
  MS_EXCEPTION_IF_NULL(swap_manager);
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  if (status == DeviceAddressStatus::kInDevice) {
#if defined(RT_MEMORY_P2PDMA)
    auto loadable_storage_info = loadable_device_address->loadable_storage_info();
    if (loadable_storage_info.file_name_.empty() || loadable_storage_info.file_name_mutable_) {
      loadable_storage_info.file_name_ = GetSwapFileName(device_address->device_id());
    }
    if (device_address->DeviceToFileDirectly(device_address->GetMutablePtr(), device_address->GetSize(),
                                             loadable_storage_info.file_name_, stream_id)) {
      loadable_device_address->set_status(DeviceAddressStatus::kInFile);
      if (device_address->GetPtr() != nullptr) {
        swap_manager->FreeDeviceMemory(device_address->GetMutablePtr());
        device_address->SetDevicePtr(nullptr);
      }
      if (loadable_storage_info.host_ptr_ != nullptr) {
        swap_manager->FreeHostMemory(loadable_storage_info.host_ptr_);
        loadable_storage_info.host_ptr_ = nullptr;
      }
      return true;
    }
#endif
    if (!MoveToHost(device_address, false, stream_id)) {
      return false;
    }
  }
  auto &loadable_storage_info = loadable_device_address->loadable_storage_info();
  if (loadable_storage_info.file_name_.empty() || loadable_storage_info.file_name_mutable_) {
    loadable_storage_info.file_name_ = GetSwapFileName(device_address->device_id());
    if (!swap_manager->CreateFile(loadable_storage_info.file_name_, GetFileAlignSize(device_address->GetSize()))) {
      MS_LOG(WARNING) << "Create file for swapping failed.";
      return false;
    }
  }
  if (!CopyHostToFile(device_address, loadable_storage_info.file_name_, loadable_storage_info.host_ptr_,
                      device_address->GetSize(), async)) {
    MS_LOG(WARNING) << "Copy data from host to file failed.";
    return false;
  }
  if (async) {
    swap_manager->AddSwappingTensor(device_address);
    loadable_device_address->set_status(DeviceAddressStatus::kInHostToFile);
  } else {
    if (loadable_storage_info.host_ptr_mutable_) {
      swap_manager->FreeHostMemory(loadable_storage_info.host_ptr_);
      loadable_storage_info.host_ptr_ = nullptr;
    }
    loadable_device_address->set_status(DeviceAddressStatus::kInFile);
  }
  return true;
}

bool LoadableUtils::CopyHostToFile(const DeviceAddress *device_address, const std::string &dst, const void *src,
                                   size_t size, bool async) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(device_address->loadable_device_address());
  auto loadable_device_address = device_address->loadable_device_address();
  MS_EXCEPTION_IF_NULL(src);
  const auto device_context = GetDeviceContext(device_address);
  MS_EXCEPTION_IF_NULL(device_context);
  const auto swap_manager = device_context->device_res_manager_->swap_manager();
  MS_EXCEPTION_IF_NULL(swap_manager);
  AsyncIOToken token;
  bool ret = swap_manager->HostMemoryToFile(dst, src, size, async, &token);
  if (!ret) {
    MS_LOG(WARNING) << "Write data from ddr to file[" << dst << "] failed.";
    return ret;
  }
  if (async) {
    loadable_device_address->swap_event().aio_token_ = token;
  }
  return ret;
}

bool LoadableUtils::CopyFileToHost(const DeviceAddress *device_address, void *dst, const std::string &src, size_t size,
                                   bool async) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(device_address->loadable_device_address());
  auto loadable_device_address = device_address->loadable_device_address();
  MS_EXCEPTION_IF_NULL(dst);
  const auto device_context = GetDeviceContext(device_address);
  MS_EXCEPTION_IF_NULL(device_context);
  const auto swap_manager = device_context->device_res_manager_->swap_manager();
  MS_EXCEPTION_IF_NULL(swap_manager);
  AsyncIOToken token;
  bool ret = swap_manager->FileToHostMemory(dst, src, size, async, &token);
  if (!ret) {
    MS_LOG(WARNING) << "Read data from file[" << src << "] to ddr failed.";
    return ret;
  }
  if (async) {
    loadable_device_address->swap_event().aio_token_ = token;
  }
  return true;
}

void LoadableUtils::ReleaseResource(const DeviceAddress *device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  auto loadable_device_address = device_address->loadable_device_address();
  if (loadable_device_address == nullptr || loadable_device_address->status() == DeviceAddressStatus::kInDevice) {
    return;
  }
  auto &loadable_storage_info = loadable_device_address->loadable_storage_info();
  const bool need_delete_file = !loadable_storage_info.file_name_.empty() && loadable_storage_info.file_name_mutable_;
  const bool need_free_host = loadable_storage_info.host_ptr_ != nullptr && loadable_storage_info.host_ptr_mutable_;
  if (need_delete_file || need_free_host) {
    auto device_context = GetDeviceContext(device_address);
    MS_EXCEPTION_IF_NULL(device_context);
    const auto swap_manager = device_context->device_res_manager_->swap_manager();
    MS_EXCEPTION_IF_NULL(swap_manager);
    if (need_delete_file) {
      (void)swap_manager->DeleteFile(loadable_storage_info.file_name_);
    }
    if (need_free_host) {
      swap_manager->FreeHostMemory(loadable_storage_info.host_ptr_);
    }
  }
}

void LoadableUtils::SetLoadableStorageInfo(const DeviceAddress *device_address,
                                           const LoadableStorageInfo &storage_info) {
  MS_EXCEPTION_IF_NULL(device_address);
  if (device_address->loadable_device_address() == nullptr) {
    device_address->set_loadable_device_address(std::make_shared<LoadableDeviceAddress>());
  }
  auto loadable_device_address = device_address->loadable_device_address();
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  loadable_device_address->set_loadable_storage_info(storage_info);
  auto &loadable_storage_info = loadable_device_address->loadable_storage_info();
  if (loadable_storage_info.host_ptr_ != nullptr) {
    loadable_device_address->set_status(DeviceAddressStatus::kInHost);
    loadable_storage_info.host_ptr_mutable_ = false;
  } else if (!loadable_storage_info.file_name_.empty()) {
    loadable_device_address->set_status(DeviceAddressStatus::kInFile);
    loadable_storage_info.file_name_mutable_ = false;
  } else {
    loadable_device_address->set_status(DeviceAddressStatus::kInDevice);
  }
}

LoadableStorageInfo LoadableUtils::GetLoadableStorageInfo(const LoadableDeviceAddressPtr &loadable_device_address) {
  MS_EXCEPTION_IF_NULL(loadable_device_address);
  return loadable_device_address->loadable_storage_info();
}

void LoadableUtils::Swap(DeviceAddress *device_address, mindspore::device::DeviceAddress *other) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(other);
  if (other == device_address) {
    return;
  }
  other->set_ptr(device_address->GetMutablePtr());

  other->set_from_mem_pool(device_address->from_mem_pool());
  other->set_deleter(device_address->deleter());
  other->set_need_sync_user_data(device_address->need_sync_user_data());
  device_address->set_ptr(nullptr);
  device_address->set_from_mem_pool(false);
  device_address->set_deleter(nullptr);
  MS_EXCEPTION_IF_NULL(device_address->kernel_tensor());
  MS_EXCEPTION_IF_NULL(other->kernel_tensor());
  device_address->kernel_tensor()->set_task_id_on_stream(other->kernel_tensor()->task_id_on_stream());
  auto other_loadable = other->loadable_device_address();
  auto self_loadable = device_address->loadable_device_address();
  if (other_loadable != nullptr) {
    MS_EXCEPTION_IF_NULL(self_loadable);
    other_loadable->set_loadable_storage_info(self_loadable->loadable_storage_info());
    other_loadable->set_status(self_loadable->status());
    other_loadable->set_offload_ptr(self_loadable->offload_ptr());
    other_loadable->set_mem_offloaded(self_loadable->mem_offloaded());
    auto self_storage_info = self_loadable->loadable_storage_info();
    self_storage_info.host_ptr_ = nullptr;
    self_storage_info.file_name_ = "";
    self_storage_info.host_ptr_mutable_ = true;
    self_storage_info.file_name_mutable_ = true;
    self_loadable->set_status(DeviceAddressStatus::kInDevice);
    self_loadable->set_offload_ptr(nullptr);
    self_loadable->set_mem_offloaded(false);
  }
}

bool LoadableUtils::Wait(const DeviceAddress *device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  auto loadable_device_address = device_address->loadable_device_address();
  if (loadable_device_address == nullptr) {
    return true;
  }
  auto &swap_event = loadable_device_address->swap_event();
  if (!swap_event.NeedWait()) {
    return true;
  }
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  const auto device_context = GetDeviceContext(device_address);
  MS_EXCEPTION_IF_NULL(device_context);
  const auto swap_manager = device_context->device_res_manager_->swap_manager();
  MS_EXCEPTION_IF_NULL(swap_manager);
  if (swap_event.device_event_ != nullptr && swap_event.device_event_->NeedWait()) {
    swap_event.device_event_->WaitEvent();
  } else if (swap_event.aio_token_ != kInvalidAsyncIOToken) {
    if (!swap_manager->WaitAsyncIO(swap_event.aio_token_)) {
      MS_LOG(WARNING) << "Wait aio failed.";
      return false;
    }
  } else {
    MS_LOG(WARNING) << "Device address is in moving, but no valid swap event can be found.";
  }
  auto status = loadable_device_address->status();
  auto loadable_storage_info = loadable_device_address->loadable_storage_info();
  if (status == DeviceAddressStatus::kInFileToHost) {
    if (loadable_storage_info.file_name_mutable_) {
      (void)swap_manager->DeleteFile(loadable_storage_info.file_name_);
      loadable_storage_info.file_name_ = "";
    }
    loadable_device_address->set_status(DeviceAddressStatus::kInHost);
  } else if (status == DeviceAddressStatus::kInDeviceToHost) {
    swap_manager->FreeDeviceMemory(device_address->GetMutablePtr());
    loadable_device_address->set_status(DeviceAddressStatus::kInHost);
  } else {
    if (loadable_storage_info.host_ptr_mutable_) {
      swap_manager->FreeHostMemory(loadable_storage_info.host_ptr_);
      loadable_storage_info.host_ptr_ = nullptr;
    }
    if (status == DeviceAddressStatus::kInHostToDevice) {
      loadable_device_address->set_status(DeviceAddressStatus::kInHost);
    } else {
      loadable_device_address->set_status(DeviceAddressStatus::kInFile);
    }
  }
  return true;
}

void LoadableUtils::SetOffloadPtr(const DeviceAddress *device_address, void *offload_ptr) {
  MS_EXCEPTION_IF_NULL(device_address);
  if (device_address->loadable_device_address() == nullptr) {
    device_address->set_loadable_device_address(std::make_shared<LoadableDeviceAddress>());
  }
  auto loadable_device_address = device_address->loadable_device_address();
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  loadable_device_address->set_offload_ptr(offload_ptr);
  loadable_device_address->set_mem_offloaded(offload_ptr != nullptr);
}

// Return whether DeviceAddress has a valid ptr.
bool LoadableUtils::IsPtrValid(const DeviceAddress *device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(device_address->loadable_device_address());
  auto loadable_device_address = device_address->loadable_device_address();
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  return device_address->GetMutablePtr() != nullptr || loadable_device_address->offload_ptr() != nullptr ||
         loadable_device_address->loadable_storage_info().host_ptr_ != nullptr ||
         !loadable_device_address->loadable_storage_info().file_name_.empty();
}

// Load first if data is offloaded and return the device ptr.
void *LoadableUtils::GetValidPtr(DeviceAddress *device_address, size_t stream_id) {
  MS_EXCEPTION_IF_NULL(device_address);
  MS_EXCEPTION_IF_NULL(device_address->loadable_device_address());
  auto loadable_device_address = device_address->loadable_device_address();
  std::lock_guard<std::recursive_mutex> lock(loadable_device_address->ptr_mutex_);
  if (loadable_device_address->mem_offloaded() && !Load(device_address, stream_id)) {
    MS_LOG(EXCEPTION) << "Load offloaded memory failed";
  }
  if (!MoveToDevice(device_address, false)) {
    MS_LOG(ERROR) << "Move data to device failed.";
    return nullptr;
  }
  return device_address->GetValidPtr(stream_id);
}
}  // namespace device
}  // namespace mindspore

/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/device/ascend_memory_pool.h"
#include <algorithm>
#include <utility>
#include "plugin/device/ascend/hal/device/ascend_memory_adapter.h"
#include "plugin/device/ascend/hal/device/ascend_gmem_adapter.h"
#include "plugin/device/ascend/hal/device/ascend_vmm_adapter.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "utils/log_adapter.h"
#include "utils/convert_utils_base.h"
#include "transform/symbol/acl_rt_symbol.h"
#include "transform/symbol/symbol_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
uint64_t Get() {
  auto ts = std::chrono::system_clock::now();
  int64_t system_t = std::chrono::duration_cast<std::chrono::nanoseconds>(ts.time_since_epoch()).count();
  return static_cast<uint64_t>(system_t);
}

DeviceMemPtr DefaultAscendMemoryPool::AllocTensorMem(size_t size, bool from_persistent_mem, bool need_recycle,
                                                     uint32_t stream_id) {
  static bool enable_prof = common::GetEnv("MS_PROF") == "1";
  if (enable_prof) {
    auto start = Get();
    auto ret = AbstractDynamicMemPool::AllocTensorMem(size, from_persistent_mem, need_recycle, stream_id);
    auto cost = Get() - start;
    MS_LOG(WARNING) << "TEST - Alloc tensor mem cost : " << cost << ", addr : " << ret << ", size : " << size
                    << ", stream_id : " << stream_id << ", from_persistent_mem : " << from_persistent_mem;

    return ret;
  }
  return AbstractDynamicMemPool::AllocTensorMem(size, from_persistent_mem, need_recycle, stream_id);
}

void DefaultAscendMemoryPool::FreeTensorMem(const DeviceMemPtr &device_addr) {
  static bool enable_prof = common::GetEnv("MS_PROF") == "1";
  if (enable_prof) {
    auto start = Get();
    AbstractDynamicMemPool::FreeTensorMem(device_addr);
    auto cost = Get() - start;
    MS_LOG(WARNING) << "TEST - Free tensor mem cost : " << cost << ", addr : " << device_addr;
  } else {
    AbstractDynamicMemPool::FreeTensorMem(device_addr);
  }
}

DeviceMemPtr DefaultEnhancedAscendMemoryPool::AllocTensorMem(size_t size, bool from_persistent_mem, bool need_recycle,
                                                             uint32_t stream_id) {
  static bool enable_prof = common::GetEnv("MS_PROF") == "1";
  if (enable_prof) {
    auto start = Get();
    auto ret = EnhancedDynamicMemPool::AllocTensorMem(size, from_persistent_mem, need_recycle, stream_id);
    auto cost = Get() - start;
    MS_LOG(WARNING) << "TEST - Alloc tensor mem cost : " << cost << ", addr : " << ret << ", size : " << size
                    << ", stream_id : " << stream_id << ", from_persistent_mem : " << from_persistent_mem;

    return ret;
  }
  return EnhancedDynamicMemPool::AllocTensorMem(size, from_persistent_mem, need_recycle, stream_id);
}

void DefaultEnhancedAscendMemoryPool::FreeTensorMem(const DeviceMemPtr &device_addr) {
  static bool enable_prof = common::GetEnv("MS_PROF") == "1";
  if (enable_prof) {
    auto start = Get();
    EnhancedDynamicMemPool::FreeTensorMem(device_addr);
    auto cost = Get() - start;
    MS_LOG(WARNING) << "TEST - Free tensor mem cost : " << cost << ", addr : " << device_addr;
  } else {
    EnhancedDynamicMemPool::FreeTensorMem(device_addr);
  }
}

DeviceMemPtr BestFitAscendMemoryPool::AllocTensorMem(size_t size, bool from_persistent_mem, bool need_recycle,
                                                     uint32_t stream_id) {
  static bool enable_prof = common::GetEnv("MS_PROF") == "1";
  if (enable_prof) {
    auto start = Get();
    auto ret = DynamicMemPoolBestFit::AllocTensorMem(size, from_persistent_mem, need_recycle, stream_id);
    auto cost = Get() - start;
    MS_LOG(WARNING) << "TEST - Alloc tensor mem cost : " << cost << ", addr : " << ret << ", size : " << size
                    << ", stream_id : " << stream_id << ", from_persistent_mem : " << from_persistent_mem;

    return ret;
  }
  return DynamicMemPoolBestFit::AllocTensorMem(size, from_persistent_mem, need_recycle, stream_id);
}

void BestFitAscendMemoryPool::FreeTensorMem(const DeviceMemPtr &device_addr) {
  static bool enable_prof = common::GetEnv("MS_PROF") == "1";
  if (enable_prof) {
    auto start = Get();
    DynamicMemPoolBestFit::FreeTensorMem(device_addr);
    auto cost = Get() - start;
    MS_LOG(WARNING) << "TEST - Free tensor mem cost : " << cost << ", addr : " << device_addr;
  } else {
    DynamicMemPoolBestFit::FreeTensorMem(device_addr);
  }
}

DefaultAscendMemoryPool::DefaultAscendMemoryPool() {
  MS_LOG(INFO) << "DefaultAscendMemoryPool constructed.";
  SetEnableVmm(AscendVmmAdapter::GetInstance().IsEnabled());
}

DefaultEnhancedAscendMemoryPool::DefaultEnhancedAscendMemoryPool() {
  MS_LOG(INFO) << "DefaultEnhancedAscendMemoryPool constructed.";
  SetEnableVmm(AscendVmmAdapter::GetInstance().IsEnabled());
}

BestFitAscendMemoryPool::BestFitAscendMemoryPool() {
  MS_LOG(INFO) << "BestFitAscendMemoryPool constructed.";
  SetEnableVmm(AscendVmmAdapter::GetInstance().IsEnabled());
}

std::shared_ptr<AbstractAscendMemoryPool> AscendMemoryPool::instance_ = nullptr;
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

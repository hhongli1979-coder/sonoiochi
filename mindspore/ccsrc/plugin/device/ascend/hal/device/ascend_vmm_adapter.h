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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_VMM_ADAPTER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_ASCEND_VMM_ADAPTER_H_

#include <atomic>
#include <memory>
#include <map>
#include <vector>

#include "acl/acl.h"
#include "utils/dlopen_macro.h"
#include "utils/hash_map.h"
#include "utils/log_adapter.h"

#include "include/backend/mem_reuse/mem_dynamic_allocator.h"
#include "plugin/device/ascend/hal/common/ascend_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
struct VmmSegment {
  size_t size;
  std::vector<aclrtDrvMemHandle> handles;
};

class AscendVmmAdapter {
 public:
  static AscendVmmAdapter &GetInstance() {
    static AscendVmmAdapter instance{};
    return instance;
  }

  AscendVmmAdapter() = default;
  ~AscendVmmAdapter();

 public:
  size_t GetRoundUpAlignSize(size_t input_size) const;
  size_t GetRoundDownAlignSize(size_t input_size) const;

  void ClearAllMemory();
  size_t AllocDeviceMem(size_t size, DeviceMemPtr *addr);
  size_t MmapDeviceMem(const size_t size, const DeviceMemPtr addr);
  size_t EagerFreeDeviceMem(const DeviceMemPtr addr, const size_t size);

  const bool IsEnabled() const {
    static bool is_vmm_enabled = common::GetEnv("MS_DEV_ENABLE_ASCEND_VMM") == "1";
    return is_vmm_enabled;
  }

 private:
  static constexpr uint64_t kVmmAlignSize = 1 << 21;  // 2MB
  DeviceMemPtr FindVmmSegment(const DeviceMemPtr addr);
  size_t GetHandleSize(size_t input_size);
  void UmapAndReleaseHandles(const DeviceMemPtr addr, const std::vector<aclrtDrvMemHandle> &handles);
  std::map<DeviceMemPtr, VmmSegment> vmm_map_;
  std::vector<DeviceMemPtr> all_reserve_mems_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif

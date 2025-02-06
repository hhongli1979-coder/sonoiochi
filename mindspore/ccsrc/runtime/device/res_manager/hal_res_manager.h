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
#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_RES_MANAGER_HAL_RES_MANAGER_H
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_RES_MANAGER_HAL_RES_MANAGER_H
#include <string>
#include <vector>
#include <map>
#include <functional>
#include <utility>
#include <memory>
#include "include/backend/visible.h"
#include "runtime/device/res_manager/hal_res_base.h"

namespace mindspore {
namespace device {
enum class DeviceTargetType { kUnknown = 0, kCPU = 1, kAscend = 2, kGPU = 3 };
using HalResManagerCreator = std::function<std::shared_ptr<HalResBase>()>;

class BACKEND_EXPORT HalResManager {
 public:
  ~HalResManager() = default;
  static HalResManager &GetInstance();
  void Register(const DeviceTargetType device_name, HalResManagerCreator &&hal_res_manager_creator);
  HalResBase *GetOrCreateResManager(const DeviceTargetType device_name);
  HalResPtr GetResManager(const DeviceTargetType device_name);

 private:
  std::map<DeviceTargetType, HalResManagerCreator> hal_res_manager_creators_;
  std::map<DeviceTargetType, HalResPtr> res_managers_;
};
class BACKEND_EXPORT HalResManagerRegister {
 public:
  HalResManagerRegister(const DeviceTargetType device_name, HalResManagerCreator &&hal_res_manager_creator) {
    HalResManager::GetInstance().Register(device_name, std::move(hal_res_manager_creator));
  }
  ~HalResManagerRegister() = default;
};

#define MS_REGISTER_HAL_RES_MANAGER(DEVICE_NAME, DEVICE_TARGET, HAL_RES_MANAGER_CLASS) \
  static const HalResManagerRegister g_res_mananger_##DEVICE_NAME##_reg(               \
    DEVICE_TARGET, []() { return std::make_shared<HAL_RES_MANAGER_CLASS>(); });

}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_RES_MANAGER_HAL_RES_MANAGER_H

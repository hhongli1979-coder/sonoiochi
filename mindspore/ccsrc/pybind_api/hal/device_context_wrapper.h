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
#ifndef MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_CONTEXT_WRAPPER_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_CONTEXT_WRAPPER_H_

#include <memory>
#include <string>
#include "runtime/hardware/device_context.h"
#include "runtime/hardware/device_context_manager.h"
#include "pybind_api/gil_scoped_long_running.h"

namespace mindspore {
namespace device {
class DeviceContextPy {
 public:
  explicit DeviceContextPy(const std::shared_ptr<DeviceContext> &device_context) : device_context_(device_context) {}

  bool initialized() const;

 private:
  std::shared_ptr<DeviceContext> device_context_;
};

class DeviceContextManagerPy {
 public:
  explicit DeviceContextManagerPy(DeviceContextManager *device_context_manager)
      : device_context_manager_(device_context_manager) {}

  DeviceContextPy GetDeviceContext(const std::string &device_target) const;

 private:
  DeviceContextManager *device_context_manager_;
};

DeviceContextManagerPy GetDeviceContextManager();
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_HAL_DEVICE_CONTEXT_WRAPPER_H_

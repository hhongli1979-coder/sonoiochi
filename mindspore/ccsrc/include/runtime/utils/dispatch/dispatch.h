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

#ifndef MINDSPORE_MINDSPORE_CCSRC_INCLUDE_RUNTIME_UTILS_RUNTIME_CONF_DISPATCH_H_
#define MINDSPORE_MINDSPORE_CCSRC_INCLUDE_RUNTIME_UTILS_RUNTIME_CONF_DISPATCH_H_

#include "runtime/utils/visible.h"
#include "ir/tensor.h"
#include "ir/anf.h"

namespace mindspore {
RUNTIME_UTILS_EXPORT bool EnableDispatch();

template <typename T>
struct is_tensor : std::false_type {};

template <>
struct is_tensor<mindspore::tensor::TensorPtr> : std::true_type {};

template <typename T>
struct is_value_tuple : std::false_type {};

template <>
struct is_value_tuple<ValueTuplePtr> : std::true_type {};

template <typename T>
device::DeviceType get_device_single(const T &input) {
  if constexpr (is_tensor<T>::value) {
    MS_LOG(DEBUG) << "Get tensor device " << device::GetDeviceNameByType(input->device_type());
    return input->device_type();
  } else if constexpr (is_value_tuple<T>::value) {
    MS_LOG(DEBUG) << "Get device from ValueTuple.";
    auto result = device::DeviceType::kUnknown;
    const auto &values = input->value();
    for (const auto &t : values) {
      if (t->template isa<mindspore::tensor::Tensor>()) {
        auto tensor = t->template cast<mindspore::tensor::TensorPtr>();
        if (tensor->device_type() > result) {
          result = tensor->device_type();
          MS_LOG(DEBUG) << "Get tensor device " << device::GetDeviceNameByType(result);
        }
      }
    }
    return result;
  } else {
    return device::DeviceType::kUnknown;
  }
}

template <typename... Args>
device::DeviceType get_device(const Args &...args) {
  auto result = device::DeviceType::kUnknown;
  auto check = [&](device::DeviceType d) {
    if (d > result) {
      result = d;
    }
  };
  (check(get_device_single(args)), ...);
  if (result == device::DeviceType::kUnknown) {
    MS_LOG(DEBUG) << "No input tensor found. Use default device_target:"
                  << device::GetDeviceNameByType(device::DeviceType::kCPU);
    return device::DeviceType::kCPU;
  }
  MS_LOG(DEBUG) << "Dispatch device " << device::GetDeviceNameByType(result);
  return result;
}
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_INCLUDE_RUNTIME_UTILS_RUNTIME_CONF_DISPATCH_H_

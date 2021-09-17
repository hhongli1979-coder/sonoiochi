/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_LITE_INCLUDE_CONTEXT_H_
#define MINDSPORE_LITE_INCLUDE_CONTEXT_H_
#include <string>
#include "include/ms_tensor.h"
#include "include/lite_utils.h"
#include "include/lite_types.h"

namespace mindspore::lite {
/// \brief CpuDeviceInfo defined for CPU's configuration information.
typedef struct CpuDeviceInfo {
  bool enable_float16_ = false; /**< prior enable float16 inference */
  CpuBindMode cpu_bind_mode_ = MID_CPU;
} CpuDeviceInfo;

/// \brief GpuDeviceInfo defined for GPU's configuration information.
typedef struct GpuDeviceInfo {
  bool enable_float16_ = false; /**< prior enable float16 inference */
  uint32_t gpu_device_id_ = 0;
} GpuDeviceInfo;

/// \brief NpuDeviceInfo defined for NPU's configuration information.
typedef struct NpuDeviceInfo {
  int frequency_ = 3; /**< npu frequency inference, low 1, medium 2, high 3, extreme 4, other values will be set to 3 */
} NpuDeviceInfo;

/// \brief Ascend310DeviceInfo defined for Ascend's configuration information.
typedef struct AscendDeviceInfo {
  uint32_t device_id_;
} AscendDeviceInfo;
/// \brief DeviceInfo defined for backend's configuration information.
struct DeviceInfo {
  CpuDeviceInfo cpu_device_info_;
  GpuDeviceInfo gpu_device_info_;
  NpuDeviceInfo npu_device_info_;
  AscendDeviceInfo ascend310_device_info_;
};

/// \brief DeviceContext defined for holding backend's configuration information.
struct DeviceContext {
  DeviceType device_type_ = DT_CPU;
  DeviceInfo device_info_;
  String provider_{};
  String provider_device_{};
  AllocatorPtr allocator_ = nullptr;
};

/// \brief Context defined for holding environment variables during runtime.
struct Context {
  String vendor_name_;
  int thread_num_ = 2; /**< thread number config for thread pool */
  bool enable_parallel_ = false;
  Vector<int> affinity_core_list_; /**< explicitly specify the core to be bound. priority use affinity core list */
  AllocatorPtr allocator = nullptr;
#ifndef NOT_USE_STL
  DeviceContextVector device_list_ = {{DT_CPU, {false, MID_CPU}}};
#else
  DeviceContextVector device_list_;
#endif  // NOT_USE_STL
  DelegatePtr delegate = nullptr;
};

struct DeviceContextChar {
  DeviceType device_type_ = DT_CPU;
  DeviceInfo device_info_;
  std::vector<char> provider_{};
  std::vector<char> provider_device_{};
  AllocatorPtr allocator_ = nullptr;
};

struct ContextChar {
  std::vector<char> vendor_name_;
  int thread_num_ = 2; /**< thread number config for thread pool */
  bool enable_parallel_ = false;
  Vector<int> affinity_core_list_; /**< explicitly specify the core to be bound. priority use affinity core list */
  AllocatorPtr allocator = nullptr;
#ifndef NOT_USE_STL
  DeviceContextVectorChar device_list_;
#else
  DeviceContextVector device_list_;
#endif  // NOT_USE_STL
  DelegatePtr delegate = nullptr;
};

inline void MS_API ContextToContextChar(const lite::Context *context,  lite::ContextChar *context_char) {
  context_char->vendor_name_ = StringToChar(context->vendor_name_);
  context_char->thread_num_ = context->thread_num_;
  context_char->enable_parallel_ = context->enable_parallel_;
  context_char->affinity_core_list_ = context->affinity_core_list_;
  context_char->allocator = context->allocator;
  context_char->delegate = context->delegate;
#ifndef NOT_USE_STL
  for (const auto &device : context->device_list_) {
    lite::DeviceContextChar dev_ctx = {device.device_type_, device.device_info_, StringToChar(device.provider_),
                                       StringToChar(device.provider_device_), device.allocator_};
    context_char->device_list_.emplace_back(dev_ctx);
  }
#else
  context_char->device_list_ = context->device_list_;
#endif
}

inline void MS_API ContextCharToContext(const lite::ContextChar *context_char, lite::Context *context) {
  context->vendor_name_ = CharToString(context_char->vendor_name_);
  context->thread_num_ = context_char->thread_num_;
  context->enable_parallel_ = context_char->enable_parallel_;
  context->affinity_core_list_ = context_char->affinity_core_list_;
  context->allocator = context_char->allocator;
  context->delegate = context_char->delegate;
#ifndef NOT_USE_STL
  for (const auto &device : context_char->device_list_) {
    lite::DeviceContext dev_ctx = {device.device_type_, device.device_info_, CharToString(device.provider_),
                                   CharToString(device.provider_device_), device.allocator_};
    context->device_list_.emplace_back(dev_ctx);
  }
#else
  context->device_list_ = context->device_list_;
#endif
}
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_INCLUDE_CONTEXT_H_

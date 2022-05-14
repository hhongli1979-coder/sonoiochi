/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/weight_decay_cpu_kernel.h"
#include <algorithm>
#include <functional>
#include "mindspore/core/ops/fusion/weight_decay_fusion.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore::kernel {
namespace {
size_t GetBaseTypeSize(TypeId type_id) {
  switch (type_id) {
    case kNumberTypeFloat16:
      return sizeof(float16);
      break;
    case kNumberTypeFloat32:
      return sizeof(float);
      break;
    case kNumberTypeBool:
      return sizeof(bool);
      break;
    default:
      MS_LOG(EXCEPTION) << "For Scale Grad input type is error: " << type_id;
  }
}

size_t GetInputSize(const std::vector<int64_t> &input_shape, const TypeId &type_id) {
  size_t input_size = GetBaseTypeSize(type_id);
  for (size_t i = 0; i < input_shape.size(); i++) {
    input_size *= input_shape[i];
  }
  return input_size;
}
}  // namespace

template <typename T>
void WeightDecayCpuKernelMod::LaunchWeightDecayPerGrad(const std::vector<AddressPtr> &inputs,
                                                       const std::vector<AddressPtr> &outputs,
                                                       float16 *weight_decay_half, float *weight_decay_float,
                                                       size_t index, size_t weight_size, bool *decay_flag) {
  T *weight = GetDeviceAddress<T>(inputs, index + 2);
  T *grad = GetDeviceAddress<T>(inputs, index + 2 + weight_size);
  T *output_addr = GetDeviceAddress<T>(outputs, index);
  T x1;
  if (weight_decay_half != nullptr) {
    x1 = static_cast<T>(*weight_decay_half);
  } else {
    x1 = static_cast<T>(*weight_decay_float);
  }

  size_t lens = outputs[index]->size > 0 ? static_cast<size_t>(outputs[index]->size / sizeof(T)) : 1;
  auto task_weight_decay = [weight, grad, x1, output_addr](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      output_addr[i] = weight[i] * x1 + grad[i];
    }
  };

  auto task_copy = [grad, output_addr](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      output_addr[i] = grad[i];
    }
  };

  if (decay_flag[index]) {
    ParallelLaunchAutoSearch(task_weight_decay, lens, this, &parallel_search_info_);
  } else {
    ParallelLaunchAutoSearch(task_copy, lens, this, &parallel_search_info_);
  }
}

bool WeightDecayCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs) {
  float16 *weight_decay_half = nullptr;
  float *weight_decay_float = nullptr;
  if (input_info_.front() == kNumberTypeFloat16) {
    weight_decay_half = GetDeviceAddress<float16>(inputs, 0);
  } else {
    weight_decay_float = GetDeviceAddress<float>(inputs, 0);
  }
  auto input_size = inputs.size();
  if ((input_size - 2) % 2 != 0) {
    MS_LOG(EXCEPTION) << "Weight Decay Op inpus size is not correct, total input size is " << input_size;
  }

  auto weight_size = (input_size - 2) / 2;
  const auto weight_offset = 2;
  auto *decay_flag = reinterpret_cast<bool *>(inputs[1]->addr);
  for (size_t i = 0; i < weight_size; i++) {
    switch (input_info_[i + weight_offset]) {
      case kNumberTypeFloat16: {
        LaunchWeightDecayPerGrad<float16>(inputs, outputs, weight_decay_half, weight_decay_float, i, weight_size,
                                          decay_flag);
        break;
      }
      case kNumberTypeFloat32: {
        LaunchWeightDecayPerGrad<float>(inputs, outputs, weight_decay_half, weight_decay_float, i, weight_size,
                                        decay_flag);
        break;
      }
      default:
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the typeid cannot be " << input_info_[i + weight_offset];
    }
  }
  return true;
}

std::vector<KernelAttr> WeightDecayCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  support_list.push_back(KernelAttr().AddSkipCheckAttr(true));
  return support_list;
}

bool WeightDecayCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::WeightDecay>(base_operator);
  kernel_name_ = kernel_ptr->name();
  auto input_size = inputs.size();
  for (size_t index = 0; index < input_size; index++) {
    auto type_id = inputs[index]->GetDtype();
    input_info_.push_back(type_id);
    auto size = GetInputSize(inputs[index]->GetShapeVector(), type_id);
    input_size_list_.push_back(size);
  }

  return true;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, WeightDecay, WeightDecayCpuKernelMod);
}  // namespace mindspore::kernel

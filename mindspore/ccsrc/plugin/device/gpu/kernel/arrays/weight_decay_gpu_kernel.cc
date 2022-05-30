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

#include "plugin/device/gpu/kernel/arrays/weight_decay_gpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
size_t GetBaseTypeSize(TypeId type_id) {
  switch (type_id) {
    case kNumberTypeFloat16:
      return sizeof(half);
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
void WeightDecayGpuKernelMod::LaunchWeightDecayPerGrad(const std::vector<AddressPtr> &inputs,
                                                       const std::vector<AddressPtr> &outputs, half *weight_decay_half,
                                                       float *weight_decay_float, size_t index, size_t weight_size,
                                                       bool *decay_flag, void *stream_ptr) {
  T *weight = GetDeviceAddress<T>(inputs, index + 2);
  T *gradient = GetDeviceAddress<T>(inputs, index + 2 + weight_size);
  T *output_addr = GetDeviceAddress<T>(outputs, index);
  if (weight_decay_half != nullptr) {
    WeightDecayKernel(outputs[index]->size / sizeof(T), weight, gradient, weight_decay_half, decay_flag, output_addr,
                      index, reinterpret_cast<cudaStream_t>(stream_ptr));
  } else {
    WeightDecayKernel(outputs[index]->size / sizeof(T), weight, gradient, weight_decay_float, decay_flag, output_addr,
                      index, reinterpret_cast<cudaStream_t>(stream_ptr));
  }
}

bool WeightDecayGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                     const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  half *weight_decay_half = nullptr;
  float *weight_decay_float = nullptr;
  auto input_size = inputs.size();
  if (input_info_.front() == kNumberTypeFloat16) {
    weight_decay_half = GetDeviceAddress<half>(inputs, 0);
  } else {
    weight_decay_float = GetDeviceAddress<float>(inputs, 0);
  }

  if ((input_size - 2) % 2 != 0) {
    MS_LOG(EXCEPTION) << "Weight Decay Op inpus size is not correct, total input size is " << input_size;
  }

  auto *decay_flag = reinterpret_cast<bool *>(inputs[1]->addr);
  auto weight_size = (input_size - 1) / 2;
  const auto weight_offset = 2;
  for (size_t i = 0; i < weight_size; i++) {
    switch (input_info_[i + weight_offset]) {
      case kNumberTypeFloat16: {
        LaunchWeightDecayPerGrad<half>(inputs, outputs, weight_decay_half, weight_decay_float, i, weight_size,
                                       decay_flag, stream_ptr);
        break;
      }
      case kNumberTypeFloat32: {
        LaunchWeightDecayPerGrad<float>(inputs, outputs, weight_decay_half, weight_decay_float, i, weight_size,
                                        decay_flag, stream_ptr);
        break;
      }
      default:
        MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the typeid cannot be " << input_info_[i + weight_offset];
    }
  }
  return true;
}

bool WeightDecayGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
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

  for (size_t index = 0; index < outputs.size(); index++) {
    auto type_id = outputs[index]->GetDtype();
    auto output_size = GetInputSize(outputs[index]->GetShapeVector(), type_id);
    output_size_list_.push_back(output_size);
  }

  return true;
}

MS_REG_GPU_KERNEL(WeightDecay, WeightDecayGpuKernelMod)
}  // namespace kernel
}  // namespace mindspore

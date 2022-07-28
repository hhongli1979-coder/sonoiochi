/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/math/float_status_gpu_kernel.h"
#include "kernel/common_utils.h"
#include <utility>

namespace {
constexpr size_t kFloatStatusInputsNum = 1;
constexpr size_t kFloatStatusOutputsNum = 1;
} 

namespace mindspore {
namespace kernel {
MS_REG_GPU_KERNEL_ONE(FloatStatus, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
                      FloatStatusGpuKernelMod, float)
MS_REG_GPU_KERNEL_ONE(FloatStatus, KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat32),
                      FloatStatusGpuKernelMod, half)
MS_REG_GPU_KERNEL_ONE(FloatStatus, KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat32),
                      FloatStatusGpuKernelMod, double)
MS_REG_GPU_KERNEL_ONE(IsInf, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, float)
MS_REG_GPU_KERNEL_ONE(IsInf, KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, half)
MS_REG_GPU_KERNEL_ONE(IsInf, KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, double)
MS_REG_GPU_KERNEL_ONE(IsNan, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, float)
MS_REG_GPU_KERNEL_ONE(IsNan, KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, half)
MS_REG_GPU_KERNEL_ONE(IsNan, KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, double)
MS_REG_GPU_KERNEL_ONE(IsFinite, KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, float)
MS_REG_GPU_KERNEL_ONE(IsFinite, KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, half)
MS_REG_GPU_KERNEL_ONE(IsFinite, KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),
                      FloatStatusGpuKernelMod, double)

template <typename T>
bool FloatStatusGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                       const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_ptr = std::dynamic_pointer_cast<ops::FloatStatus>(base_operator);
  kernel_name_ = kernel_ptr->name();
  auto tensor_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(tensor_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_ptr;
    return false;
  }
  auto shape = outputs[kIndex0]->GetShapeVector();
  is_null_input_ = CHECK_SHAPE_NULL(shape, kernel_name, "input");
  if (is_null_input_) {
    InitSizeLists();
    return true;
  }
  input_size_ = sizeof(T) * SizeOf(shape);
  auto iter = kOpTypeMap.find(kernel_name_);
  if (iter == kOpTypeMap.end()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name << ", only support these types: FloatStatus, IsInf, IsNan, IsFinite "
                      << "currently, but got " << kernel_name;
  }
  kernel_name_ = iter->second;

  if (kernel_name_ == OP_STATUS) {
    output_size_ = sizeof(float);
  } else {
    output_size_ = input_size_ / sizeof(T) * sizeof(bool);
  }
  InitSizeLists();
  return true;
}

int FloatStatusGpuKernelMod::Resize(
  const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
  const std::vector<KernelTensorPtr> &outputs,
  const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {  // check input size
  if (inputs.size() != kFloatStatusInputsNum || outputs.size() != kFloatStatusOutputsNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input and output size must be " << kFloatStatusInputsNum
                  << " and " << kFloatStatusOutputsNum << ", but got " << inputs.size() << " and "
                  << outputs.size();
    return KRET_RESIZE_FAILED;
  }
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<std::vector<int64_t>> output_shapes;

  std::vector<int64_t> input_params_shape = inputs[kIndex0]->GetShapeVector();
  (void)input_shapes.emplace_back(input_params_shape);
  std::vector<int64_t> output_shape = outputs[kIndex0]->GetShapeVector();
  (void)output_shapes.emplace_back(output_shape);

  if (helper_ptr_->CalMemSize(input_shapes, output_shapes) == -1) {
    return KRET_RESIZE_FAILED;
  }
  return KRET_OK;

template <typename T>
bool FloatStatusGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  if (is_null_input_) {
    return true;
  }
  T *input = GetDeviceAddress<T>(inputs, 0);

  switch (kernel_name_) {
    case OP_STATUS: {
      float *output = GetDeviceAddress<float>(outputs, 0);
      FillDeviceArray(outputs[0]->size / sizeof(float), output, 0.0f, reinterpret_cast<cudaStream_t>(stream_ptr));
      CalFloatStatus(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(stream_ptr));
    break;
    }
    case OP_INF: {
      bool *output = GetDeviceAddress<bool>(outputs, 0);
      CalIsInf(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(stream_ptr));
      break;
    }
    case OP_NAN: {
      bool *output = GetDeviceAddress<bool>(outputs, 0);
      CalIsNan(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(stream_ptr));
      break;
    }
    case OP_FINITE: {
      bool *output = GetDeviceAddress<bool>(outputs, 0);
      CalIsFinite(input_size_ / sizeof(T), input, output, reinterpret_cast<cudaStream_t>(stream_ptr));
      break;
    }
    default: {
      MS_LOG(EXCEPTION) << "FloatStatus type " << kernel_name_ << " is not supported.";
    }
  }
  return true;
}
                      
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, FloatStatus, FloatStatusGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

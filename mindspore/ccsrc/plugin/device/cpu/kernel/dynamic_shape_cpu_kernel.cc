/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/dynamic_shape_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kTensorShapeInputsNum = 1;
constexpr size_t kTensorShapeOutputsNum = 1;
}  // namespace

bool TensorShapeCpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto pair = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!pair.first) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "',  does not support " << kernel_attr;
    return false;
  }
  return true;
}

int TensorShapeCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != 0) {
    return ret;
  }
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kTensorShapeInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kTensorShapeOutputsNum, kernel_name_);
  input_shape_ = inputs[kIndex0]->GetShapeVector();
  output_shape_ = outputs[kIndex0]->GetShapeVector();
  if (output_shape_.size() != 1) {
    MS_LOG(ERROR) << "For '" << kernel_name_
                  << "', the dimension of output must be 1-D, but got: " << output_shape_.size();
  }
  if (output_shape_[0] != SizeToLong(input_shape_.size())) {
    MS_LOG(ERROR) << "For '" << kernel_name_
                  << "', 'output_shape_[0]' must be equal to the dimension of input, but got 'output_shape_[0]': "
                  << output_shape_[0] << " and the dimension of input: " << input_shape_.size();
  }
  input_dtype_ = inputs[0]->GetDtype();
  return KRET_OK;
}

bool TensorShapeCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  bool ret = true;
  switch (input_dtype_) {
    case (kNumberTypeInt32): {
      ret = LaunchKernel<int32_t>(inputs, outputs);
      break;
    }
    case (kNumberTypeInt64): {
      ret = LaunchKernel<int64_t>(inputs, outputs);
      break;
    }
    case (kNumberTypeUInt32): {
      ret = LaunchKernel<uint32_t>(inputs, outputs);
      break;
    }
    case (kNumberTypeUInt64): {
      ret = LaunchKernel<uint64_t>(inputs, outputs);
      break;
    }
    case (kNumberTypeFloat16): {
      ret = LaunchKernel<float16>(inputs, outputs);
      break;
    }
    case (kNumberTypeFloat32): {
      ret = LaunchKernel<float>(inputs, outputs);
      break;
    }
    case (kNumberTypeBool): {
      ret = LaunchKernel<bool>(inputs, outputs);
      break;
    }
    case (kNumberTypeFloat64): {
      ret = LaunchKernel<double>(inputs, outputs);
      break;
    }
    default:
      ret = false;
      MS_LOG(ERROR) << "For" << kernel_name_ << ", unsupported input data type: " << TypeIdToString(input_dtype_);
  }
  return ret;
}

template <typename T>
bool TensorShapeCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &outputs) {
  auto output_addr = reinterpret_cast<int64_t *>(outputs[0]->addr);
  for (size_t i = 0; i < LongToSize(output_shape_[0]); ++i) {
    output_addr[i] = input_shape_[i];
  }
  return true;
}

std::vector<KernelAttr> TensorShapeCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
    KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeInt64),
  };
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, TensorShape, TensorShapeCpuKernelMod);
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, DynamicShape, TensorShapeCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

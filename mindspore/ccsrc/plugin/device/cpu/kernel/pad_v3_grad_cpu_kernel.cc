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

#include <algorithm>
#include <array>
#include <iostream>
#include <vector>
#include "plugin/device/cpu/kernel/pad_v3_grad_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
namespace mindspore {
namespace kernel {
namespace {
constexpr int64_t kTwo = 2;
constexpr int64_t kThree = 3;
constexpr int64_t kFour = 4;
constexpr int64_t kFive = 5;
constexpr int64_t kSix = 6;
constexpr size_t kPadV3GradInputsNum = 2;
constexpr size_t kPadV3GradOutputsNum = 1;
const std::vector<std::string> mode_list = {"reflect", "edge"};
}  // namespace

void PadV3GradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  pad_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  paddings_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  mode = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "mode");
  paddings_contiguous = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, "paddings_contiguous");
}

template <typename T>
void PadV3GradCpuKernelMod::paddings_type(const std::vector<AddressPtr> &inputs,
                                          const std::vector<AddressPtr> &outputs) const {
  if (pad_dtype_ == kNumberTypeInt32) {
    LaunchKernel<T, int32_t>(inputs, outputs);
  } else if (pad_dtype_ == kNumberTypeInt64) {
    LaunchKernel<T, int64_t>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of 'paddings' should be int32 or int64, but got "
                      << TypeIdLabel(pad_dtype_);
  }
}

bool PadV3GradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                   const std::vector<kernel::AddressPtr> &workspace,
                                   const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kPadV3GradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kPadV3GradOutputsNum, kernel_name_);
  if (dtype_ == kNumberTypeFloat16) {
    paddings_type<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    paddings_type<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    paddings_type<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt8) {
    paddings_type<int8_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt16) {
    paddings_type<int16_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt32) {
    paddings_type<int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    paddings_type<int64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt8) {
    paddings_type<uint8_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt16) {
    paddings_type<uint16_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt32) {
    paddings_type<uint32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeUInt64) {
    paddings_type<uint64_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    paddings_type<complex64>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    paddings_type<complex128>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dtype of 'input_x' should be float16, float32, float64, or int8, int16, int32, int64, "
                         "uint8, uint16, uint32, uint64, complex64, complex128, but got "
                      << TypeIdLabel(dtype_);
  }
  return true;
}

template <typename T1, typename T2>
void PadV3GradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &outputs) const {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kPadV3GradInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kPadV3GradOutputsNum, kernel_name_);
  auto *paddings_ptr = reinterpret_cast<T2 *>(inputs[1]->addr);
  int64_t paddings_num_elem = paddings_shape_[0];
  std::vector<T2> paddings = std::vector<T2>(kSix);
  for (int64_t i = 0; i < paddings_num_elem; ++i) {
    const T2 data = paddings_ptr[i];
    paddings[i] = data;
  }
  if (paddings_num_elem == kTwo) {
    paddings[kTwo] = 0;
    paddings[kThree] = 0;
    paddings[kFour] = 0;
    paddings[kFive] = 0;
  }
  if (paddings_num_elem == kFour) {
    paddings[kFour] = 0;
    paddings[kFive] = 0;
  }
  if (paddings_contiguous == "false" && paddings_num_elem == kSix) {
    std::vector<T2> tmp = paddings;
    paddings[1] = tmp[kThree];
    paddings[kTwo] = tmp[1];
    paddings[kThree] = tmp[kFour];
    paddings[kFour] = tmp[kTwo];
  }
  if (paddings_contiguous == "false" && paddings_num_elem == kFour) {
    std::vector<T2> tmp = paddings;
    paddings[1] = tmp[kTwo];
    paddings[kTwo] = tmp[1];
  }
  auto input = reinterpret_cast<T1 *>(inputs[0]->addr);
  auto output = reinterpret_cast<T1 *>(outputs[0]->addr);

  const int64_t shape_dims = output_shape_.size();
  std::array<uint64_t, kFour> input_stride = {1, input_shape_.cend()[-1] * input_shape_.cend()[-kTwo],
                                              input_shape_.cend()[-1], 1};
  std::array<uint64_t, kFour> output_stride = {1, output_shape_.cend()[-1] * output_shape_.cend()[-kTwo],
                                               output_shape_.cend()[-1], 1};
  int64_t higher_dims = 1;
  if (shape_dims > kThree) {
    for (int64_t i = 0; i < shape_dims - kThree; ++i) {
      higher_dims *= output_shape_[i];
    }
    for (int64_t i = 1; i <= kThree; ++i) {
      input_stride[0] *= input_shape_.cend()[-i];
      output_stride[0] *= output_shape_.cend()[-i];
    }
  }
  const int64_t data_num = output_shape_[shape_dims - 3];
  for (int64_t h = 0; h < higher_dims; ++h) {
    for (int64_t i = 0; i < data_num; ++i) {
      for (uint64_t j = 0; j < output_shape_.cend()[-kTwo]; ++j) {
        for (uint64_t k = 0; k < output_shape_.cend()[-1]; ++k) {
          T1 data = *(input + h * input_stride[0] + (i + paddings[kFour]) * input_stride[1] +
                      (j + paddings[kTwo]) * input_stride[kTwo] + (k + paddings[0]) * input_stride[kThree]);
          output[h * output_stride[0] + i * output_stride[1] + j * output_stride[kTwo] + k * output_stride[kThree]] =
            data;
        }
      }
    }
  }
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, PadV3Grad, PadV3GradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

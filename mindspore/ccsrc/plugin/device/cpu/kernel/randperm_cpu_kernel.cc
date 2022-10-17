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

#include "plugin/device/cpu/kernel/randperm_cpu_kernel.h"
#include <random>
#include <vector>
#include <algorithm>
#include "Eigen/Core"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
const uint32_t kInputNum = 1;
const uint32_t kOutputNum = 1;
const uint32_t kInputDims = 1;
const uint32_t kInputSizes = 2;
}  // namespace

void RandpermCPUKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  cnode_ptr_ = kernel_node;
  if (!cnode_ptr_.lock()) {
    MS_LOG(EXCEPTION) << "cnode_ptr_ is expired.";
  }
  input_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  output_type_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  seed_ = static_cast<int64_t>(common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed"));
  auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  size_t input_count = common::AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_count != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 1, but got " << input_count;
  }
  size_t output_count = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_count != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be 1, but got " << output_count;
  }
  max_length_ = static_cast<size_t>(common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "max_length"));
  if (max_length_ < 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the value of max_length cannot be less than 1, but got "
                      << max_length_;
  }
  if (input_shape[0] >= kInputSizes) {
    MS_EXCEPTION(ValueError) << "The input tensor shape must be less than 2.";
  }
  if (input_shape.size() > kInputDims) {
    MS_EXCEPTION(ValueError) << "The input tensor must be a 0-D or 1-D tensor.";
  }
  if (seed_ < 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', the attr seed must be greater than or equal to 0, but got data: " << seed_ << ".";
  }
}

bool RandpermCPUKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                  const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  if (input_type == kNumberTypeInt32 || input_type == kNumberTypeInt64) {
    if (output_type_ == kNumberTypeInt32) {
      LaunchKernel<int32_t>(inputs, outputs);
    } else if (output_type_ == kNumberTypeInt64) {
      LaunchKernel<int64_t>(inputs, outputs);
    } else if (output_type_ == kNumberTypeInt16) {
      LaunchKernel<int16_t>(inputs, outputs);
    } else if (output_type_ == kNumberTypeInt8) {
      LaunchKernel<int8_t>(inputs, outputs);
    } else if (output_type_ == kNumberTypeUInt8) {
      LaunchKernel<uint8_t>(inputs, outputs);
    } else if (output_type_ == kNumberTypeFloat32) {
      LaunchKernel<float>(inputs, outputs);
    } else if (output_type_ == kNumberTypeFloat64) {
      LaunchKernel<double>(inputs, outputs);
    } else if (output_type_ == kNumberTypeFloat16) {
      LaunchKernelFp16(inputs, outputs);
    } else {
      MS_EXCEPTION(TypeError)
        << "For '" << kernel_name_
        << "', the output data type must be one of uint8, int8, int16, int32, int64, float, float16, double.";
    }
  }
  return true;
}

template <typename T2>
bool RandpermCPUKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  auto node_ = cnode_ptr_.lock();
  MS_EXCEPTION_IF_NULL(inputs[0]);
  int64_t *input_tensor = reinterpret_cast<int64_t *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_tensor);
  n_data_ = reinterpret_cast<int *>(inputs[0]->addr)[0];
  auto prim = common::AnfAlgo::GetCNodePrimitive(node_);
  max_length_ = GetValue<int64_t>(prim->GetAttr("max_length"));
  if (n_data_ < 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim->name()
                             << "', the input n must be greater than 0, but got data: " << n_data_ << ".";
  }
  if (n_data_ > max_length_) {
    MS_LOG(EXCEPTION) << "For '" << prim->name() << "', n (" << n_data_ << ") cannot exceed max_length (" << max_length_
                      << ")";
  }
  auto output = reinterpret_cast<T2 *>(outputs[0]->addr);
  size_t output_elem_num = outputs[0]->size / sizeof(T2);
  std::random_device rd;
  seed_ = common::AnfAlgo::GetNodeAttr<int64_t>(node_, "seed");
  seed_ = (seed_ != 0) ? seed_ : rd();
  T2 pad_ = static_cast<T2>(common::AnfAlgo::GetNodeAttr<int64_t>(node_, "pad"));
  ShapeVector out_shape;
  out_shape.push_back(max_length_);
  std::vector<T2> temp;
  std::mt19937 gen(seed_);
  for (int64_t i = 0; i < n_data_; i++) {
    temp.push_back(i);
  }
  shuffle(temp.begin(), temp.end(), gen);
  for (int64_t i = 0; i < (max_length_ - n_data_); i++) {
    temp.push_back(pad_);
  }
  for (size_t j = 0; j < output_elem_num; j++) {
    *(output + j) = temp[j];
  }
  common::AnfAlgo::SetOutputInferTypeAndShape({output_type_}, {out_shape}, cnode_ptr_.lock().get());
  return true;
}

bool RandpermCPUKernelMod::LaunchKernelFp16(const std::vector<AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &outputs) {
  auto node_ = cnode_ptr_.lock();
  auto output = reinterpret_cast<Eigen::half *>(outputs[0]->addr);
  size_t output_elem_num = outputs[0]->size;
  auto prim = common::AnfAlgo::GetCNodePrimitive(node_);
  n_data_ = reinterpret_cast<int *>(inputs[0]->addr)[0];
  max_length_ = GetValue<int64_t>(prim->GetAttr("max_length"));
  if (n_data_ < 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim->name()
                             << "', the input n must be greater than 0, but got data: " << n_data_ << ".";
  }
  if (n_data_ > max_length_) {
    MS_LOG(EXCEPTION) << "For '" << prim->name() << "', n (" << n_data_ << ") cannot exceed max_length (" << max_length_
                      << ")";
  }
  std::random_device rd;
  seed_ = common::AnfAlgo::GetNodeAttr<int64_t>(node_, "seed");
  seed_ = (seed_ != 0) ? seed_ : rd();
  pad_ = static_cast<float>(common::AnfAlgo::GetNodeAttr<int64_t>(node_, "pad"));
  ShapeVector out_shape;
  out_shape.push_back(max_length_);
  std::vector<float> temp;
  std::mt19937 gen(seed_);
  for (int64_t i = 0; i < n_data_; i++) {
    temp.push_back(i);
  }
  shuffle(temp.begin(), temp.end(), gen);
  for (int64_t i = 0; i < (max_length_ - n_data_); i++) {
    temp.push_back(pad_);
  }
  for (size_t j = 0; j < output_elem_num; j++) {
    *(output + j) = static_cast<Eigen::half>(temp[j]);
  }
  common::AnfAlgo::SetOutputInferTypeAndShape({output_type_}, {out_shape}, cnode_ptr_.lock().get());
  return true;
}

std::vector<KernelAttr> RandpermCPUKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list = {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
                                          KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
                                          KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
                                          KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
                                          KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
                                          KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
                                          KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
                                          KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeUInt8),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat16),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat64),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt8),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt16),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
                                          KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Randperm, RandpermCPUKernelMod);
}  // namespace kernel
}  // namespace mindspore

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
const uint32_t kInputNum = 0;
const uint32_t kOutputNum = 1;
constexpr int64_t kParallelDataNumSameShape = 8 * 1024;
}  // namespace

void RandpermCPUKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  cnode_ptr_ = kernel_node;
  output_type_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  int64_t seed_ = static_cast<int64_t>(common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "seed"));
  int64_t layout_ = static_cast<int64_t>(common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "layout"));
  int64_t n_data_ = static_cast<int64_t>(common::AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "n"));
  if (seed_ < 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', the attr seed must be greater than or equal to 0, but got data: " << seed_ << ".";
  }
  if (layout_ < 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', the attr layout must be greater than or equal to 0, but got data: " << layout_
                             << ".";
  }
  if (n_data_ < 0) {
    MS_EXCEPTION(ValueError) << "For '" << kernel_name_
                             << "', the required attr n must be greater than 0, but got data: " << n_data_ << ".";
  }
}

bool RandpermCPUKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                  const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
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
  return true;
}

template <typename T1>
bool RandpermCPUKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  auto node_ = cnode_ptr_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "cnode_ptr_ is expired.";
  }
  auto output = reinterpret_cast<T1 *>(outputs[0]->addr);
  size_t output_elem_num = outputs[0]->size / sizeof(T1);
  auto prim = common::AnfAlgo::GetCNodePrimitive(node_);
  auto n_data_ = GetValue<int64_t>(prim->GetAttr("n"));
  int seed_ = common::AnfAlgo::GetNodeAttr<int64_t>(node_, "seed");
  ShapeVector out_shape;
  out_shape.push_back(n_data_);
  std::vector<T1> temp;
  std::mt19937 gen(seed_);
  if (n_data_ <= kParallelDataNumSameShape) {
    for (auto i = 0; i < n_data_; i++) {
      temp.push_back(i);
    }
    shuffle(temp.begin(), temp.end(), gen);
    for (size_t j = 0; j < output_elem_num; j++) {
      *(output + j) = temp[j];
    }
  }
  common::AnfAlgo::SetOutputInferTypeAndShape({output_type_}, {out_shape}, cnode_ptr_.lock().get());
  return true;
}

bool RandpermCPUKernelMod::LaunchKernelFp16(const std::vector<AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &outputs) {
  auto node_ = cnode_ptr_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "cnode_ptr_ is expired.";
  }
  auto output = reinterpret_cast<Eigen::half *>(outputs[0]->addr);
  size_t output_elem_num = outputs[0]->size;
  auto prim = common::AnfAlgo::GetCNodePrimitive(node_);
  auto n_data_ = GetValue<int64_t>(prim->GetAttr("n"));
  int seed_ = common::AnfAlgo::GetNodeAttr<int64_t>(node_, "seed");
  ShapeVector out_shape;
  out_shape.push_back(n_data_);
  std::vector<float> temp;
  std::mt19937 gen(seed_);
  if (n_data_ <= kParallelDataNumSameShape) {
    for (auto i = 0; i < n_data_; i++) {
      temp.push_back(i);
    }
    shuffle(temp.begin(), temp.end(), gen);
    for (size_t j = 0; j < output_elem_num; j++) {
      *(output + j) = static_cast<Eigen::half>(temp[j]);
    }
  }
  common::AnfAlgo::SetOutputInferTypeAndShape({output_type_}, {out_shape}, cnode_ptr_.lock().get());
  return true;
}

std::vector<KernelAttr> RandpermCPUKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list = {
    KernelAttr().AddOutputAttr(kNumberTypeUInt8),   KernelAttr().AddOutputAttr(kNumberTypeFloat32),
    KernelAttr().AddOutputAttr(kNumberTypeFloat16), KernelAttr().AddOutputAttr(kNumberTypeFloat64),
    KernelAttr().AddOutputAttr(kNumberTypeInt8),    KernelAttr().AddOutputAttr(kNumberTypeInt16),
    KernelAttr().AddOutputAttr(kNumberTypeInt32),   KernelAttr().AddOutputAttr(kNumberTypeInt64)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Randperm, RandpermCPUKernelMod);
}  // namespace kernel
}  // namespace mindspore

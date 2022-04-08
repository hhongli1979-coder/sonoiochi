/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/identityn_cpu_kernel.h"
#include <algorithm>
#include <cmath>
#include <ctime>

namespace mindspore {
namespace kernel {
bool IdentityNCpuKernelMod::CheckType(TypeId idx_type) {
  bool is_in = (support_types.find(idx_type) != support_types.end());
  if (!is_in) {
    MS_EXCEPTION(TypeError) << "IdentityN not suppot data type [" << TypeIdLabel(idx_type) << "].";
  }
  return true;
}

void IdentityNCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  in_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  out_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  if (in_num != out_num) {
    MS_EXCEPTION(ValueError) << "IdentityN input tensor number should same to outputs but get [" << in_num << "] != ["
                             << out_num << "].";
  }
  for (size_t idx = 0; idx < in_num; ++idx) {
    auto idx_type = AnfAlgo::GetInputDeviceDataType(kernel_node, idx);
    (void)CheckType(idx_type);
    auto out_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, idx);
    if (idx_type != out_type) {
      MS_EXCEPTION(TypeError) << "IdentityN input tensor datatype should be same to output. But datatype ["
                              << TypeIdLabel(idx_type) << "] != [" << TypeIdLabel(out_type) << "].";
    }
  }
}

bool IdentityNCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                   const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), in_num, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), out_num, kernel_name_);
  for (size_t idx = 0; idx < in_num; ++idx) {
    auto idx_in_addr = inputs[idx]->addr;
    size_t idx_in_size = inputs[idx]->size;
    auto idx_out_addr = outputs[idx]->addr;
    size_t idx_out_size = outputs[idx]->size;
    if (idx_in_addr == idx_out_addr) {
      continue;
    }
    if (idx_in_size > idx_out_size) {
      MS_EXCEPTION(TypeError)
        << "IdentityN output tensor memory size less than input tensor memory size. in memory size: [" << idx_in_size
        << "] out memory size: [" << idx_out_size << "].";
    }
    int cpret = memcpy_s(idx_out_addr, idx_out_size, idx_in_addr, idx_in_size);
    if (cpret != EOK) {
      MS_EXCEPTION(ResourceUnavailable) << "IdentityN memcpy_s to output failed.";
    }
  }
  return true;
}

std::vector<KernelAttr> IdentityNCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeBool),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
    KernelAttr().AddAllSameAttr(false).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeBool).AddOutputAttr(kNumberTypeBool),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
    KernelAttr().AddAllSameAttr(true).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64)};
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, IdentityN, IdentityNCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

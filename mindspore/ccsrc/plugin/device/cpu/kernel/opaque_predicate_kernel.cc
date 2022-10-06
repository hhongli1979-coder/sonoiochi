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

#include "plugin/device/cpu/kernel/opaque_predicate_kernel.h"
#include <utility>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "mindspore/ccsrc/kernel/registry_opaque_predicate.h"

namespace mindspore {
namespace kernel {
template <typename T>
bool OpaquePredicateKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &workspace,
                                            const std::vector<AddressPtr> &outputs) {
  auto input1 = reinterpret_cast<T *>(inputs[0]->addr);
  auto input2 = reinterpret_cast<T *>(inputs[1]->addr);
  bool *output = reinterpret_cast<bool *>(outputs[0]->addr);


//  float result = *input1 + *input2;
//  MS_LOG(WARNING) << "debug result: " << result;
//  MS_LOG(WARNING) << "debug input1: " << *input1;
//  MS_LOG(WARNING) << "debug input2: " << *input2;
//
//  if (*input1 + *input2 < 100) {
//    output[0] = true;
//    MS_LOG(WARNING) << "debug less than 100";
//    MS_LOG(WARNING) << "debug addr of output[0]: " << &(output[0]);
//
//  } else {
//    MS_LOG(WARNING) << "debug not less than 100";
//    output[0] = false;
//  }
  output[0] = CustomizedOpaquePredicate::GetInstance().run_function(static_cast<float>(*input1), static_cast<float>(*input2));
  MS_LOG(WARNING) << "debug output[0] after : " << output[0];
  return true;
}

void OpaquePredicateKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "OnesLike does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
}

std::vector<std::pair<KernelAttr, OpaquePredicateKernelMod::OpaquePredicateFunc>> OpaquePredicateKernelMod::func_list_ =
  {{KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
    &OpaquePredicateKernelMod::LaunchKernel<float>}};

std::vector<KernelAttr> OpaquePredicateKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, OpaquePredicateFunc> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, OpaquePredicate, OpaquePredicateKernelMod);

}  // namespace kernel
}  // namespace mindspore

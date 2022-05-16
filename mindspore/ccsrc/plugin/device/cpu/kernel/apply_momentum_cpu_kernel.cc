/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/apply_momentum_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kApplyMomentumInputsNum = 5;
}  // namespace

void ApplyMomentumCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = kernel_node->fullname_with_scope();
  param_name_ = common::AnfAlgo::GetInputNode(kernel_node, 0)->fullname_with_scope();
}

bool ApplyMomentumCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kApplyMomentumInputsNum, kernel_name_);
  if (inputs[0]->size != inputs[1]->size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the type of input 'accumulation' and 'variable' must be "
                         "same, but got the memory size of 'accumulation': "
                      << inputs[1]->size << " and 'variable': " << inputs[0]->size;
  }
  if (inputs[0]->size != inputs[3]->size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the type of input 'gradient' and 'variable' must be "
                         "same, but got the memory size of 'gradient': "
                      << inputs[3]->size << " and 'variable': " << inputs[0]->size;
  }

  auto before_weight_context = PrintContent<float>(inputs[0]->addr, inputs[0]->size);
  MS_LOG(ERROR) << param_name_ << " " << kernel_name_ << " " << inputs[0]->addr << " " << before_weight_context;

  auto *weight = reinterpret_cast<float *>(inputs[0]->addr);
  auto *accumulate = reinterpret_cast<float *>(inputs[1]->addr);
  float learning_rate = reinterpret_cast<float *>(inputs[2]->addr)[0];
  const auto *gradient = reinterpret_cast<float *>(inputs[3]->addr);
  float moment = reinterpret_cast<float *>(inputs[4]->addr)[0];
  size_t elem_num = inputs[0]->size / sizeof(float);
  for (size_t i = 0; i < elem_num; ++i) {
    accumulate[i] = accumulate[i] * moment + gradient[i];
    weight[i] -= accumulate[i] * learning_rate;
  }

  auto weight_context = PrintContent<float>(inputs[0]->addr, inputs[0]->size);
  auto accumulate_context = PrintContent<float>(inputs[1]->addr, inputs[1]->size);
  auto learning_rate_context = PrintContent<float>(inputs[2]->addr, inputs[2]->size);
  auto gradient_context = PrintContent<float>(inputs[3]->addr, inputs[3]->size);
  auto moment_context = PrintContent<float>(inputs[4]->addr, inputs[4]->size);
  auto output_context = PrintContent<float>(outputs[0]->addr, outputs[0]->size);

  MS_LOG(ERROR) << param_name_ << " " << kernel_name_ << " " << inputs[0]->addr << " " << weight_context;
  MS_LOG(ERROR) << param_name_ << " " << kernel_name_ << " " << inputs[1]->addr << " " << accumulate_context;
  MS_LOG(ERROR) << param_name_ << " " << kernel_name_ << " " << inputs[2]->addr << " " << learning_rate_context;
  MS_LOG(ERROR) << param_name_ << " " << kernel_name_ << " " << inputs[3]->addr << " " << gradient_context;
  MS_LOG(ERROR) << param_name_ << " " << kernel_name_ << " " << inputs[4]->addr << " " << moment_context;
  MS_LOG(ERROR) << param_name_ << " " << kernel_name_ << " " << outputs[0]->addr << " " << output_context;
  return true;
}

std::vector<KernelAttr> ApplyMomentumCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutInRef(0, 0),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutInRef(0, 0)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ApplyMomentum, ApplyMomentumCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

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

#include "plugin/device/cpu/kernel/apply_keras_momentum_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kApplyKasMomentumInputsNum = 5;
constexpr size_t kLearningRateIndex = 2;
constexpr size_t kGradientIndex = 3;
constexpr size_t kMomentumIndex = 4;
}  // namespace

void ApplyKerasMomentumCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  if (common::AnfAlgo::HasNodeAttr(USE_NESTEROV, kernel_node)) {
    use_nesterov_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, USE_NESTEROV);
  }
}

bool ApplyKerasMomentumCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &,
                                            const std::vector<kernel::AddressPtr> &) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kApplyKasMomentumInputsNum, kernel_name_);
  if (inputs[0]->size != inputs[1]->size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the type of input 'accumulation' and 'variable' should be "
                         "same, but got the memory size of 'accumulation': "
                      << inputs[1]->size << " and 'variable': " << inputs[0]->size;
  }
  if (inputs[0]->size != inputs[kGradientIndex]->size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the type of input 'gradient' and 'variable' should be "
                         "same, but got the memory size of 'gradient': "
                      << inputs[kGradientIndex]->size << " and 'variable': " << inputs[0]->size;
  }

  if (dtype_ == kNumberTypeFloat16) {
    LaunchApplyKerasMomentum<float16>(inputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchApplyKerasMomentum<float>(inputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of 'var' should be Float16 or Float32, but got "
                      << TypeIdToType(dtype_)->ToString();
  }

  return true;
}

template <typename T>
void ApplyKerasMomentumCpuKernelMod::LaunchApplyKerasMomentum(const std::vector<AddressPtr> &inputs) {
  auto *weight = reinterpret_cast<T *>(inputs[0]->addr);
  auto *accumulate = reinterpret_cast<T *>(inputs[1]->addr);
  auto learning_rate = reinterpret_cast<T *>(inputs[kLearningRateIndex]->addr)[0];
  const auto *gradient = reinterpret_cast<T *>(inputs[kGradientIndex]->addr);
  auto moment = reinterpret_cast<T *>(inputs[kMomentumIndex]->addr)[0];

  // multithreading
  size_t length = inputs[0]->size / sizeof(T);
  auto task = [&](size_t start, size_t end) {
    for (size_t i = start; i < end; i++) {
      accumulate[i] = accumulate[i] * moment - gradient[i] * learning_rate;
      if (use_nesterov_) {
        weight[i] += accumulate[i] * moment - gradient[i] * learning_rate;
      } else {
        weight[i] += accumulate[i];
      }
    }
  };

  ParallelLaunchAutoSearch(task, length, this, &parallel_search_info_);
}

std::vector<KernelAttr> ApplyKerasMomentumCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutInRef(0, 0)
                                                       .AddOutInRef(1, 1),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutInRef(0, 0)
                                                       .AddOutInRef(1, 1)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ApplyKerasMomentum, ApplyKerasMomentumCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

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

#include "plugin/device/cpu/kernel/apply_adagrad_da_cpu_kernel.h"

#include <thread>
#include <vector>
#include "apply_adagrad_da_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSizeFloat16 = 2;
constexpr size_t kSizeFloat32 = 4;
constexpr size_t kSizeInt32 = 4;
constexpr size_t kSizeInt64 = 8;
constexpr size_t kApplyAdagradDAInputsNum = 8;
constexpr size_t kApplyAdagradDAOutputsNum = 3;
}  // namespace

void ApplyAdagradDACpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
}

bool ApplyAdagradDACpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                        const std::vector<AddressPtr> &outputs) {
  CheckParam(inputs, outputs);
  if (dtype_ == kNumberTypeFloat16) {
    LaunchKernel<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of 'var' must be Float16 or Float32, but got "
                      << TypeIdToType(dtype_)->ToString();
  }
  return true;
}

void ApplyAdagradDACpuKernelMod::CheckParam(const std::vector<AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &outputs) const {
  // inputs: var, gradient_accumulator, gradient_squared_accumulator, grad, lr, l1, l2, global_step
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kApplyAdagradDAInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kApplyAdagradDAOutputsNum, kernel_name_);
  if (inputs[0]->size != inputs[1]->size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the shape and dtype of 'gradient_accumulator' and 'var' must be the same, "
                         "but got the memory size of 'gradient_accumulator': "
                      << inputs[1]->size << " and 'var': " << inputs[0]->size;
  }
  if (inputs[0]->size != inputs[2]->size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the shape and dtype of 'gradient_squared_accumulator' and 'var' must be the same, "
                         "but got the memory size of 'gradient_squared_accumulator': "
                      << inputs[2]->size << " and 'var': " << inputs[0]->size;
  }
  if (inputs[0]->size != inputs[3]->size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the shape and dtype of 'grad' and 'var' must be the same, "
                         "but got the memory size of 'grad': "
                      << inputs[3]->size << " and 'var': " << inputs[0]->size;
  }
  if (inputs[4]->size != kSizeFloat16 && inputs[4]->size != kSizeFloat32) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the 'lr' must be float16(memory size: 2) or float32(memory size:4), but got 'lr': "
                      << inputs[4] << ", with memory size: " << inputs[4]->size << " bytes.";
  }
  if (inputs[5]->size != kSizeFloat16 && inputs[5]->size != kSizeFloat32) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the 'l1' must be float16(memory size: 2) or float32(memory size:4), but got 'l1': "
                      << inputs[5] << ", with memory size: " << inputs[5]->size << " bytes.";
  }
  if (inputs[6]->size != kSizeFloat16 && inputs[6]->size != kSizeFloat32) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the 'l2' must be float16(memory size: 2) or float32(memory size:4), but got 'l2': "
                      << inputs[6] << ", with memory size: " << inputs[6]->size << " bytes.";
  }
  if (inputs[7]->size != kSizeInt32 && inputs[7]->size != kSizeInt64) {
    MS_LOG(EXCEPTION)
      << "For '" << kernel_name_
      << "', the 'global_step' must be int32(memory size: ) or int64(memory size:), but got 'global_step': "
      << inputs[7] << ", with memory size: " << inputs[7]->size << " bytes.";
  }
}

template <typename T>
void ApplyAdagradDACpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                              const std::vector<AddressPtr> &outputs) {
  auto *var = reinterpret_cast<T *>(inputs[0]->addr);
  auto *gradient_accumulator = reinterpret_cast<T *>(inputs[1]->addr);
  auto *gradient_squared_accumulator = reinterpret_cast<T *>(inputs[2]->addr);
  const auto *grad = reinterpret_cast<T *>(inputs[3]->addr);
  const auto *lr = reinterpret_cast<T *>(inputs[4]->addr);
  const auto *l1 = reinterpret_cast<T *>(inputs[5]->addr);
  const auto *l2 = reinterpret_cast<T *>(inputs[6]->addr);
  const auto *global_step = reinterpret_cast<T *>(inputs[7]->addr);

  // multithreading
  size_t length = inputs[0]->size / sizeof(T);
  auto task = [this, &var, &gradient_accumulator, &gradient_squared_accumulator, &grad, &lr, &l1, &l2, &global_step](
                size_t start, size_t end) {
    LaunchApplyAdagradDA(var, gradient_accumulator, gradient_squared_accumulator, grad, lr, l1, l2, global_step, start,
                         end);
  };
  CPUKernelUtils::ParallelForAutoSearch(task, length, &parallel_search_info_);

  // Copy result to output tensor
  auto output_var = reinterpret_cast<T *>(outputs[0]->addr);
  auto output_gradient_accumulator = reinterpret_cast<T *>(outputs[1]->addr);
  auto output_gradient_squared_accumulator = reinterpret_cast<T *>(outputs[2]->addr);
  auto ret = memcpy_s(output_var, outputs[0]->size, var, inputs[0]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
  ret = memcpy_s(output_gradient_accumulator, outputs[1]->size, gradient_accumulator, inputs[1]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
  ret = memcpy_s(output_gradient_squared_accumulator, outputs[2]->size, gradient_squared_accumulator, inputs[2]->size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', launch kernel error: memcpy failed. Error no: " << ret;
  }
}

template <typename T>
void ApplyAdagradDACpuKernelMod::LaunchApplyAdagradDA(T *var, T *gradient_accumulator, T *gradient_squared_accumulator,
                                                      const T *grad, const T *lr, const T *l1, const T *l2,
                                                      const T *global_step, size_t start, size_t end) const {
  for (size_t i = start; i < end; i++) {
    gradient_accumulator[i] += grad[i];
    gradient_squared_accumulator[i] += grad[i] * grad[i];
    auto minus_one = static_cast<T>(-1);
    auto zeros = static_cast<T>(0);
    auto tmp_val =
      l1[0] > zeros
        ? float16(Sign(float(gradient_accumulator[i]))) *
            max(abs(float16(gradient_accumulator[i]) - float16(l1[0]) * float16(global_step[0])), float16(zeros))
        : float16(gradient_accumulator[i]);
    auto x_value = float16(minus_one) * float16(lr[0]) * tmp_val;
    auto y_value = l2[0] * global_step[0] * lr[0] + sqrt(gradient_squared_accumulator[i]);
    // update var
    var[i] = static_cast<T>(x_value) / static_cast<T>(y_value);
  }
}

std::vector<KernelAttr> ApplyAdagradDACpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> kernel_attr_list = {KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeFloat32)
                                                       .AddInputAttr(kNumberTypeInt32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32)
                                                       .AddOutputAttr(kNumberTypeFloat32),
                                                     KernelAttr()
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeFloat16)
                                                       .AddInputAttr(kNumberTypeInt64)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)
                                                       .AddOutputAttr(kNumberTypeFloat16)};
  return kernel_attr_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, ApplyAdagradDA, ApplyAdagradDACpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

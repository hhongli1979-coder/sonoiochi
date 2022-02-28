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

#include "backend/kernel_compiler/cpu/apply_adadelta_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSizeFloat16 = 2;
constexpr size_t kSizeFloat32 = 4;
constexpr size_t kInputSize = 7;
constexpr size_t kOutputSize = 3;
}  // namespace
void ApplyAdadeltaCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  dtype_ = AnfAlgo::GetPrevNodeOutputInferDataType(kernel_node, 0);
}

bool ApplyAdadeltaCPUKernel::Launch(const std::vector<AddressPtr> &inputs,
                                    const std::vector<AddressPtr> & /*workspace*/,
                                    const std::vector<AddressPtr> &outputs) {
  CheckParam(inputs, outputs);

  if (dtype_ == kNumberTypeFloat16) {
    LaunchKernel<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  }

  return true;
}

void ApplyAdadeltaCPUKernel::CheckParam(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  // inputs: var, accum, accum_update, lr, rho, epsilon, gradient
  if (inputs.size() != kInputSize) {
    MS_LOG(EXCEPTION) << "Input number is " << inputs.size() << ", but ApplyAdadelta needs " << kInputSize
                      << " inputs.";
  }

  // outputs: var, accum, accum_update
  if (outputs.size() != kOutputSize) {
    MS_LOG(EXCEPTION) << "Output number is " << outputs.size() << ", but ApplyAdadelta needs " << kOutputSize
                      << " outputs.";
  }

  if (inputs[0]->size != inputs[1]->size || inputs[0]->size != inputs[2]->size || inputs[0]->size != inputs[6]->size) {
    MS_LOG(EXCEPTION) << "Error input data size!";
  }

  if (inputs[3]->size != kSizeFloat16 && inputs[3]->size != kSizeFloat32) {
    MS_LOG(EXCEPTION) << "The attribute lr and grad must be float16 or float32!";
  }
}

template <typename T>
void ApplyAdadeltaCPUKernel::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                          const std::vector<AddressPtr> &outputs) {
  auto var = reinterpret_cast<T *>(inputs[0]->addr);
  auto accum = reinterpret_cast<T *>(inputs[1]->addr);
  auto accum_update = reinterpret_cast<T *>(inputs[2]->addr);
  auto lr = reinterpret_cast<T *>(inputs[3]->addr);
  auto rho = reinterpret_cast<T *>(inputs[4]->addr);
  auto epsilon = reinterpret_cast<T *>(inputs[5]->addr);
  auto gradient = reinterpret_cast<T *>(inputs[6]->addr);

  // multithreading
  size_t length = inputs[0]->size / sizeof(T);
  auto task = [&](size_t start, size_t end) {
    LaunchApplyAdadelta<T *>(var, accum, accum_update, lr, rho, epsilon, gradient, start, end);
  };
  CPUKernelUtils::ParallelFor(task, length);

  // Copy result to output tensor
  auto output_var = reinterpret_cast<T *>(outputs[0]->addr);
  auto output_accum = reinterpret_cast<T *>(outputs[1]->addr);
  auto output_accum_update = reinterpret_cast<T *>(outputs[2]->addr);
  if (memcpy_s(output_var, outputs[0]->size, var, inputs[0]->size) != EOK) {
    MS_LOG(EXCEPTION) << "Launch kernel error: memcpy failed.";
  }

  if (memcpy_s(output_accum, outputs[1]->size, accum, inputs[1]->size) != EOK) {
    MS_LOG(EXCEPTION) << "Launch kernel error: memcpy failed.";
  }

  if (memcpy_s(output_accum_update, outputs[2]->size, accum_update, inputs[2]->size) != EOK) {
    MS_LOG(EXCEPTION) << "Launch kernel error: memcpy failed.";
  }
}

template <typename T>
void ApplyAdadeltaCPUKernel::LaunchApplyAdadelta(T const var, T const accum, T const accum_update, T const lr,
                                                 T const rho, T const epsilon, T const gradient, size_t start,
                                                 size_t end) {
  // DataType can only be float32 or float16, so eps will not be zero.
  using DataType = typename std::iterator_traits<T>::value_type;
  const DataType one = DataType(1);
  for (size_t i = start; i < end; ++i) {
    // accum = \rho * accum + (1 - \rho) * grad^2
    accum[i] = rho[0] * accum[i] + (one - rho[0]) * gradient[i] * gradient[i];
    // \text{update} = \sqrt{\text{accum_update} + \epsilon} * \frac{grad}{\sqrt{accum + \epsilon}}
    DataType update = sqrt(accum_update[i] + epsilon[0]) * gradient[i] / sqrt(accum[i] + epsilon[0]);
    // \text{accum_update} = \rho * \text{accum_update} + (1 - \rho) * update^2
    accum_update[i] = rho[0] * accum_update[i] + (one - rho[0]) * update * update;
    // var -= lr * update
    var[i] -= lr[0] * update;
  }
}
}  // namespace kernel
}  // namespace mindspore

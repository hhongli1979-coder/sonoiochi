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

#include "plugin/device/cpu/kernel/multinomial_cpu_kernel.h"
#include <Eigen/Dense>
#include <algorithm>
#include <random>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {

void MultinomialCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  input_shape_ = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  output_dtype_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  input0_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  input1_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);

  const size_t x_rank_max = 2;
  const size_t x_rank_min = 1;
  // The dimensions of input tensor must be 1 or 2, with data type of double.
  if (input_shape_.size() == x_rank_min) {
    workspace_size_list_.push_back(input_shape_[0] * sizeof(double));
  } else if (input_shape_.size() == x_rank_max) {
    workspace_size_list_.push_back(input_shape_[1] * sizeof(double));
  }

  seed_ = static_cast<int>(GetValue<int64_t>(common::AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("seed")));
  seed2_ = static_cast<int>(GetValue<int64_t>(common::AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("seed2")));
  int64_t RNG_seed = 0;
  if (seed2_ > 0) {
    RNG_seed = seed2_;
  } else if (seed_ > 0) {
    RNG_seed = seed_;
  } else {
    std::random_device rd;
    RNG_seed = static_cast<int64_t>(rd());
  }
  rng_.seed(LongToUlong(RNG_seed));
}

template <typename T_in, typename T_out>
bool MultinomialCpuKernelMod::MultinomialCompute(const std::vector<kernel::AddressPtr> &inputs,
                                                 const std::vector<kernel::AddressPtr> &workspace,
                                                 const std::vector<kernel::AddressPtr> &outputs) {
  const int64_t inputs_size = 2;
  if (inputs.size() != inputs_size) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs should be 2, but got " << inputs.size()
                      << " input(s).";
  }
  if (workspace.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of workspace should be 1, but got "
                      << workspace.size() << " workspace(s).";
  }
  if (outputs.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of outputs should be 1, but got " << outputs.size()
                      << " output(s).";
  }
  MS_EXCEPTION_IF_NULL(inputs[0]);
  MS_EXCEPTION_IF_NULL(inputs[1]);
  MS_EXCEPTION_IF_NULL(workspace[0]);
  MS_EXCEPTION_IF_NULL(outputs[0]);

  auto *input_tensor = reinterpret_cast<T_in *>(inputs[0]->addr);
  int num_sample = reinterpret_cast<int *>(inputs[1]->addr)[0];
  auto *output = reinterpret_cast<T_out *>(outputs[0]->addr);
  auto *cumulative_value = reinterpret_cast<double *>(workspace[0]->addr);

  // check num_samples nonnegative
  if (num_sample < 0.0) {
    MS_EXCEPTION(ValueError) << "num_samples should be a nonnegative number, but got " << num_sample << ".";
  }

  MS_EXCEPTION_IF_NULL(input_tensor);
  MS_EXCEPTION_IF_NULL(output);
  MS_EXCEPTION_IF_NULL(cumulative_value);

  size_t num_row = 1;
  if (input_shape_.size() == 2) {
    num_row = input_shape_[0];
  }
  size_t num_col = input_shape_[input_shape_.size() - 1];

  cumulative_value[num_row * num_col] = {0};
  for (size_t i = 0; i < num_row; ++i) {
    // Compute the cumulative array.
    cumulative_value[i * num_col] = static_cast<double>(input_tensor[i * num_col]);
    for (size_t j = 1; j < num_col; ++j) {
      size_t index = i * num_col + j;
      cumulative_value[index] = cumulative_value[index - 1] + static_cast<double>(input_tensor[index]);
    }

    // Normalize the cumulative array.
    double sum = cumulative_value[(i + 1) * num_col - 1];
    if (sum != 0.0) {
      for (size_t k = 0; k < num_col; ++k) {
        size_t index = i * num_col + k;
        cumulative_value[index] /= sum;
      }
    }

    // Initialize random generator.
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    // Sample data from cumulative array.
    for (int n = 0; n < num_sample; ++n) {
      auto rand_prob = dist(rng_);
      int begin = 0;
      int end = num_col - 1;

      while (end - begin > 0) {
        int pivot = begin + (end - begin) / 2;
        auto pivot_prob = cumulative_value[i * num_col + pivot];
        if (pivot_prob > rand_prob) {
          end = pivot;
        } else {
          begin = pivot + 1;
        }
      }
      output[i * num_sample + n] = begin;
    }
  }
  return true;
}

bool MultinomialCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                     const std::vector<kernel::AddressPtr> &workspace,
                                     const std::vector<kernel::AddressPtr> &outputs) {
  if (input0_dtype_ == kNumberTypeFloat16 && input1_dtype_ == kNumberTypeInt32 && output_dtype_ == kNumberTypeInt32) {
    return MultinomialCompute<float16, int32_t>(inputs, workspace, outputs);
  } else if (input0_dtype_ == kNumberTypeFloat32 && input1_dtype_ == kNumberTypeInt32 &&
             output_dtype_ == kNumberTypeInt32) {
    return MultinomialCompute<float, int32_t>(inputs, workspace, outputs);
  } else if (input0_dtype_ == kNumberTypeFloat64 && input1_dtype_ == kNumberTypeInt32 &&
             output_dtype_ == kNumberTypeInt32) {
    return MultinomialCompute<double, int32_t>(inputs, workspace, outputs);
  } else if (input0_dtype_ == kNumberTypeFloat16 && input1_dtype_ == kNumberTypeInt32 &&
             output_dtype_ == kNumberTypeInt64) {
    return MultinomialCompute<float16, int64_t>(inputs, workspace, outputs);
  } else if (input0_dtype_ == kNumberTypeFloat32 && input1_dtype_ == kNumberTypeInt32 &&
             output_dtype_ == kNumberTypeInt64) {
    return MultinomialCompute<float, int64_t>(inputs, workspace, outputs);
  } else if (input0_dtype_ == kNumberTypeFloat64 && input1_dtype_ == kNumberTypeInt32 &&
             output_dtype_ == kNumberTypeInt64) {
    return MultinomialCompute<double, int64_t>(inputs, workspace, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For Multinational, the data type not supported.";
  }
  return true;
}

std::vector<KernelAttr> MultinomialCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
    KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
    KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
    KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64)};
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Multinomial, MultinomialCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

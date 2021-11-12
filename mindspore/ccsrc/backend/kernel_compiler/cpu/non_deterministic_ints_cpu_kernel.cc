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

#include "backend/kernel_compiler/cpu/non_deterministic_ints_cpu_kernel.h"
#include <cmath>
#include <ctime>
#include <random>
#include "runtime/device/cpu/cpu_device_address.h"
#include "backend/kernel_compiler/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
const uint32_t kInputNum = 1;
const uint32_t kOutputNum = 1;
constexpr int64_t kParallelDataNums = 7 * 1024;
}  // namespace

void NonDeterministicIntsCPUKernel::InitKernel(const CNodePtr& kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  if (input_type != kNumberTypeInt64) {
    MS_EXCEPTION(TypeError) << "The dtype of input  must be int32 or int64";
  }
  if (input_shape[0] < 2) {
    MS_EXCEPTION(ValueError) << "The input dim size must > 2";
  }
  output_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  if (output_type != kNumberTypeInt32 && output_type != kNumberTypeInt64) {
    MS_EXCEPTION(TypeError) << "The output data type must be one of int32 or int64";
  }
}

bool NonDeterministicIntsCPUKernel::Launch(const std::vector<AddressPtr>& inputs,
                                           const std::vector<AddressPtr>& workspace,
                                           const std::vector<AddressPtr>& outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  if (output_type == kNumberTypeInt32) {
    LaunchKernel<int32_t>(inputs, outputs);
  } else if (output_type == kNumberTypeInt64) {
    LaunchKernel<int64_t>(inputs, outputs);
  } else {
    MS_EXCEPTION(TypeError) << "The output data type must be one of int32 or int64";
    return false;
  }
  return true;
}

template <typename T>
bool NonDeterministicIntsCPUKernel::LaunchKernel(const std::vector<AddressPtr>& inputs,
                                                 const std::vector<AddressPtr>& outputs) const {
  auto input = reinterpret_cast<int64_t*>(inputs[0]->addr);
  auto output = reinterpret_cast<T*>(outputs[0]->addr);
  size_t input_elem_num = inputs[0]->size / sizeof(int64_t);
  size_t output_elem_num = outputs[0]->size / sizeof(T);
  for (size_t i = 0; i < input_elem_num; i++) {
    if (input[i] <= 0) {
      MS_EXCEPTION(ValueError) << "The input dim size must > 0";
      return false;
    }
  }
  if (output_elem_num <= kParallelDataNums) {
    auto max_data = std::numeric_limits<T>::max();
    std::default_random_engine seed(time(0));
    std::uniform_int_distribution<T> u(-max_data, max_data);
    for (size_t j = 0; j < output_elem_num; j++) {
      output[j] = u(seed);
    }
  } else {
      auto task = [&](size_t start, size_t end) {
        auto max_data = std::numeric_limits<T>::max();
        std::default_random_engine seed(time(0));
        std::uniform_int_distribution<T> u(-max_data, max_data);
        for (size_t i = start; i < end; ++i) {
          output[i] = u(seed);
        }
      };
      CPUKernelUtils::ParallelFor(task, output_elem_num);
    }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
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

#include "backend/kernel_compiler/cpu/logspace_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "backend/kernel_compiler/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kLogSpaceInputsNum = 2;
constexpr size_t kLogSpaceOutputsNum = 1;
}  // namespace

void LogSpaceCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != kLogSpaceInputsNum) {
    MS_LOG(ERROR) << "Input num is " << input_num << ", but RandomChoiceWithMask needs 2 input.";
  }

  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != kLogSpaceOutputsNum) {
    MS_LOG(ERROR) << "Output num is " << output_num << ", but RandomChoiceWithMask needs 1 outputs.";
  }

  auto input_shape_1 = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto input_shape_2 = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  auto input_shape_size_1 = input_shape_1.size();
  auto input_shape_size_2 = input_shape_2.size();
  if (input_shape_size_1 != 1) {
    MS_LOG(ERROR) << "Start input is " << input_shape_size_1
                  << "-D, but LogSapce supports only 1-D  inputs.";
  }
  if (input_shape_size_2 != 1) {
    MS_LOG(ERROR) << "End input is " << input_shape_size_2
                  << "-D, but LogSapce supports only 1-D  inputs.";
  }

  std::vector<int64_t> steps_ = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "steps");
  std::vector<int64_t> base_ = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(kernel_node, "base");
  auto dtype_attr = AnfAlgo::GetNodeAttr<std::vector<string>>(kernel_node, "dtype");
  dtype_ = kNumberTypeFloat16;//dtype_attr->cast<TypePtr>();
  steps = steps_[0];
  base = base_[0];
  output_size_ = steps;
}

bool LogSpaceCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat16) {
    LaunchKernel<float16>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt32) {
    LaunchKernel<int32_t>(inputs, outputs);
  } else if (dtype_ == kNumberTypeInt64) {
    LaunchKernel<int64_t>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "Unsupported input data type: " << dtype_;
  }
  return true;
}

template <typename T>
void LogSpaceCPUKernel::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                  const std::vector<AddressPtr> &outputs) {
  auto *input_start_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto *input_end_addr = reinterpret_cast<T *>(inputs[1]->addr);
//   auto *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
//   T input_start = *reinterpret_cast<T *>(inputs[0]->GetData());
//   T input_end = *reinterpret_cast<T *>(inputs[1]->GetData());
  T input_start = input_start_addr[0];
  T input_end = input_end_addr[1];
  auto *output_addr = reinterpret_cast<T *>(outputs[0]->addr);
  double w = (input_end - input_start) / (steps - 1);
  double q = pow(base, w);
  double input_start_value = input_start;
  for (uint64_t i = 0; i < steps; i++) {
    double end_num = pow(base, input_start_value) * pow(q, i);
    *(output_addr + i) = static_cast<T>(end_num);
  }
}
}  // namespace kernel
}  // namespace mindspore
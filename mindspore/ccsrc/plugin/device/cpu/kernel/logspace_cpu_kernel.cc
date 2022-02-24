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

#include <string>
#include "plugin/device/cpu/kernel/logspace_cpu_kernel.h"
#include <Eigen/Dense>
#include <algorithm>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kLogSpaceInputsNum = 2;
constexpr size_t kLogSpaceOutputsNum = 1;
}  // namespace

template <typename S, typename T>
void LogSpaceCpuKernelMod<S, T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kLogSpaceInputsNum, AnfAlgo::GetCNodeName(kernel_node));
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kLogSpaceOutputsNum, AnfAlgo::GetCNodeName(kernel_node));
  auto input_shape_1 = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto input_shape_2 = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  auto input_shape_size_1 = input_shape_1.size();
  auto input_shape_size_2 = input_shape_2.size();
  if (input_shape_size_1 > 0) {
    MS_EXCEPTION(ValueError) << "For LogSpace, Start input is " << input_shape_size_1
                  << "-D, but LogSapce supports only 0-D  inputs.";
  }
  if (input_shape_size_2 > 0) {
    MS_EXCEPTION(ValueError) << "For LogSpace, End input is " << input_shape_size_2
                  << "-D, but LogSapce supports only 0-D  inputs.";
  } 
  steps_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "steps");
  if (steps_ < 0) {
    MS_EXCEPTION(ValueError) << "For LogSpace, steps is " << steps_
                  << ", but steps should be greater than 0.";
  }
  base_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "base");
}

template <typename S, typename T>
bool LogSpaceCpuKernelMod<S, T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &,
                                      const std::vector<kernel::AddressPtr> &outputs) {
  auto *input_start_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto *input_end_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto input_start = input_start_addr[0];
  auto input_end = input_end_addr[0];
  auto *output_addr = reinterpret_cast<S *>(outputs[0]->addr);
  if(steps_ > 0){
    double w = (input_end - input_start) / (steps_ - 1);
    double q = pow(base_, w);
    double input_start_value = input_start;
    for (size_t i = 0; i < steps_; i++) {
      double item = pow(base_, input_start_value) * pow(q, i);
      *(output_addr + i) = static_cast<S>(item);
    }
  }
  else if(steps_ == 1){
    double w = 1;
    double q = pow(base_, w);
    double input_start_value = input_start;
    for (size_t i = 0; i < steps_; i++) {
      double item = pow(base_, input_start_value) * pow(q, i);
      *(output_addr + i) = static_cast<S>(item);
    }
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
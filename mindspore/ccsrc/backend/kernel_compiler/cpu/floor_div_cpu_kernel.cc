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

#include "backend/kernel_compiler/cpu/floor_div_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
  constexpr size_t kFloorDivInputsNum = 2;
  constexpr size_t kFloorDivOutputsNum = 1;
}  // namespace

void FloorDivCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
//  校验输入的个数以及类型是否正确
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != 2) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but FloorDivCPUKernel needs 2 inputs.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but FloorDivCPUKernel needs 1 output.";
  }
  input_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);;
  if (dtype_map_.find(input_dtype_) == dtype_map_.end()) {
    MS_LOG(EXCEPTION) << "Unsupported input[0] type found.";
  }
  input_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);;
  if (dtype_map_.find(input_dtype_) == dtype_map_.end()) {
    MS_LOG(EXCEPTION) << "Unsupported input[1] type found.";
  }

}

template <typename T>
void FloorDivCPUKernel::SpecialLaunch(int64_t start, int64_t end, const T *in1, const T *in2, T *out){
  for (int64_t i = start; i < end; ++i) {
    if (*(in2 + i) == static_cast<T>(0)) {
      MS_LOG(EXCEPTION) << "Invalid argumengt: Division by zero.";
    }
    *(out + i) = std::floor(*(in1 + i) / *(in2 + i));
  }

}

bool FloorDivCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kFloorDivInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kFloorDivOutputsNum, kernel_name_);

//  获取两个输入的shape以及计算个数
  auto input0_data_num = inputs[0]->size / sizeof(int);
//  auto input1_data_num = inputs[1]->size / sizeof(int);

  auto *in0 = reinterpret_cast<int *>(inputs[0]->addr);
  auto *in1 = reinterpret_cast<int *>(inputs[1]->addr);
  auto *out = reinterpret_cast<int *>(outputs[0]->addr);
  MS_LOG(EXCEPTION) << "============CPUCPUCPU＝＝＝＝＝＝＝＝＝＝＝";

  SpecialLaunch<int>(0, input0_data_num, in0, in1, out);
  return true;

}
}  // namespace kernel
}  // namespace mindspore

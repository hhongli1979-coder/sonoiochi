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

#include "backend/kernel_compiler/cpu/fillV2_cpu_kernel.h"

#include <cmath>
#include <string>
#include <thread>

#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kFillV2InputsNum = 2;
constexpr size_t kFillV2OutputsNum = 1;
}  // namespace

void FillV2CPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);

  // 获取第一个输入的数据类型并校验
  input1_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto input1_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if (input1_shape_.size() != 1) {
    MS_LOG(EXCEPTION) << "the shape size of the input1 must be equals to 1.";
  }
  // 获取
  auto input2_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  auto input2_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  if (input2_shape_.size() != 0) {
    MS_LOG(EXCEPTION) << "the shape size of the input2 must be equals to 0, the input2 must be a scalar.";
  }
  output_dtype_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  output_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

  if (input1_dtype_ != kNumberTypeInt32 && input1_dtype_ != kNumberTypeInt64) {
    MS_LOG(EXCEPTION) << "the datatype of the input1 not support, support datatype: int32, int64.";
  }

  if (input2_dtype_ != output_dtype_) {
    MS_LOG(EXCEPTION) << "the data type of the input2 does not match the data type of the output.";
  }
}

bool FillV2CPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                             const std::vector<kernel::AddressPtr> &outputs) {
  // 检查输入输出个数
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kFillV2InputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kFillV2OutputsNum, kernel_name_);

  // 根据第一个输入获取输出的形状
  std::vector<int64_t> dims;
  switch (input1_dtype_) {
    case (kNumberTypeInt32):
      CalculateDims<int32_t>(inputs[0], &dims);
      break;
    case (kNumberTypeInt64):
      CalculateDims<int64_t>(inputs[0], &dims);
      break;
    default:
      MS_LOG(EXCEPTION) << "the datatype of the input1 not support, support datatype: int32, int64.";
  }

  // 检验输出形状
  auto output = outputs[0];
  std::vector<int64_t> output_new_shape_;
  auto num = output_shape_.size();
  for (size_t i = 0; i < num; i++) {
    auto element = static_cast<int64_t>(output_shape_[i]);
    output_new_shape_.emplace_back(element);
  }
  if (output_new_shape_ != dims) {
    MS_LOG(EXCEPTION) << "the shape of output is error, the data of the input1 not match the shape of the output.";
  }

  // 根据输出的不同数据类型进行填充
  auto value = inputs[1];
  switch (output_dtype_) {
    case (kNumberTypeBool):
      LaunchKernel<bool>(&output, value);
      break;
    case (kNumberTypeInt8):
      LaunchKernel<int8_t>(&output, value);
      break;
    case (kNumberTypeInt16):
      LaunchKernel<int16_t>(&output, value);
      break;
    case (kNumberTypeInt32):
      LaunchKernel<int32_t>(&output, value);
      break;
    case (kNumberTypeInt64):
      LaunchKernel<int64_t>(&output, value);
      break;
    case (kNumberTypeUInt8):
      LaunchKernel<uint8_t>(&output, value);
      break;
    case (kNumberTypeUInt16):
      LaunchKernel<uint16_t>(&output, value);
      break;
    case (kNumberTypeUInt32):
      LaunchKernel<uint32_t>(&output, value);
      break;
    case (kNumberTypeUInt64):
      LaunchKernel<uint64_t>(&output, value);
      break;
    case (kNumberTypeFloat16):
      LaunchKernel<float16>(&output, value);
      break;
    case (kNumberTypeFloat32):
      LaunchKernel<float>(&output, value);
      break;
    case (kNumberTypeFloat64):
      LaunchKernel<double>(&output, value);
      break;
    default:
      MS_LOG(EXCEPTION) << "the datatype of the input2 not support, support datatype: bool, int8, int16, int32, int64, uint8, uint16, uint32, uint64, float16, float32, float64.";
  }
  return true;
}

template <typename T>
void FillV2CPUKernel::CalculateDims(const AddressPtr &input, std::vector<int64_t> *dims) {
  MS_EXCEPTION_IF_NULL(input);
  auto *input_data = reinterpret_cast<T *>(input->addr);
  size_t data_num = input->size / sizeof(T);
  for (size_t i = 0; i < data_num; i++) {
    auto dim = static_cast<int64_t>(input_data[i]);
    if (dim < 0) {
      MS_LOG(EXCEPTION) << "the data of the input1 must all be greater than 0, there is a negative value in input1.";
    }
    if (dim == 0) {
      MS_LOG(EXCEPTION) << "the data of the input1 must all be greater than 0, there is a zero value in input1.";
    }
    (*dims).emplace_back(dim);
  }
}

template <typename T>
void FillV2CPUKernel::LaunchKernel(AddressPtr *output, const AddressPtr &value) {
  auto *output_data = reinterpret_cast<T *>((*output)->addr);
  auto *value_data = reinterpret_cast<T *>((value->addr));
  size_t lens = static_cast<size_t>((*output)->size / sizeof(T));
  auto task = [output_data, value_data](const size_t start, const size_t end) {
    for (size_t i = start; i < end; i++) {
      output_data[i] = *value_data;
    }
  };
  ParallelLaunchAutoSearch(task, lens, this, &parallel_search_info_);
}
}  // namespace kernel
}  // namespace mindspore
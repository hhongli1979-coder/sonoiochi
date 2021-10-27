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

#include "backend/kernel_compiler/cpu/triu_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include <Eigen/Dense>

namespace mindspore {
namespace kernel {

void TriuCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  input_x_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  output_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  diagonal_ = AnfAlgo:: GetNodeAttr<int64_t>(kernel_node, "diagonal");

  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != 1) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but TriuCPUKernel needs 1 input.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != 1) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but TriuCPUKernel needs 1 output.";
  }

}

template <typename T>
void TriuCPUKernel::TriuLaunch(const std::vector<AddressPtr> &input, const std::vector<AddressPtr> &output){

  using MatrixMap = Eigen::Map<
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  MatrixMap input_(reinterpret_cast<T *>(input[0]->addr),
                  input_shape[0], input_shape[1]);
  MatrixMap output_(reinterpret_cast<T *>(output[0]->addr),
                   output_shape[0], output_shape[1]);
  if (diagonal_ == 0) {
    output_ = input_.template triangularView<Eigen::Upper>();
  } else if (diagonal_ == -1) {
    output_ = input_.template triangularView<Eigen::Upper>();
    std::size_t i = 0;
    while (i + 1 < input_shape[0] && i < input_shape[1]) {
      output_(i + 1, i) = input_(i + 1, i);
      i++;
    }
  } else {
    output_ = input_.template triangularView<Eigen::StrictlyUpper>();
  }

}

bool TriuCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                               const std::vector<kernel::AddressPtr> &,
                               const std::vector<kernel::AddressPtr> &outputs) {
  if ((diagonal_ > 1 || diagonal_ < -1)) {
    MS_LOG(EXCEPTION) << "The value of diagonal must be in the range of[-1, 1], but got: " << diagonal_;
  }

  if (input_x_dtype_ == kNumberTypeInt8) {
    TriuLaunch<int8_t>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeInt16) {
    TriuLaunch<int16_t>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeInt32) {
    TriuLaunch<int32_t>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeInt64) {
    TriuLaunch<int64_t>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeFloat16) {
    TriuLaunch<float16>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeFloat32) {
    TriuLaunch<float>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeFloat64) {
    TriuLaunch<double>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeUInt8) {
    TriuLaunch<uint8_t>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeUInt16) {
    TriuLaunch<uint16_t>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeUInt32) {
    TriuLaunch<uint32_t>(inputs, outputs);
  } else if (input_x_dtype_ == kNumberTypeUInt64) {
    TriuLaunch<uint64_t>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "Unsupported input data type: " << input_x_dtype_;
  }
  return true;

}
}  // namespace kernel
}  // namespace mindspore

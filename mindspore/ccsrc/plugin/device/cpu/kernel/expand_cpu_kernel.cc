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

#include "plugin/device/cpu/kernel/expand_cpu_kernel.h"
#include <algorithm>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "plugin/device/cpu/kernel/eigen/eigen_common_utils.h"


namespace mindspore {
namespace kernel {
namespace {
const size_t kExpandInputsNum = 2;
const size_t kExpandOutputsNum = 1;
const size_t kNoBroadcastValue = 1;
} // namespace

void ExpandCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != kExpandInputsNum) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but ExpandCPUKernel needs 2 inputs.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != kExpandOutputsNum) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but ExpandCPUKernel needs 1 output.";
  }
  input_x_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input_x_dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  input_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  output_y_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
}

bool ExpandCPUKernel::Launch(const std::vector<AddressPtr> &inputs,
                             const std::vector<AddressPtr> &,
                             const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kExpandInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kExpandOutputsNum, kernel_name_);
  switch (input_x_dtype_) {
    case kNumberTypeFloat16:
      std::cout<<"input_x_dtype_:"<<"kNumberTypeFloat16"<<std::endl;
      return ExpandCompute<float16>(inputs, outputs);
    case kNumberTypeFloat32:
      std::cout<<"input_x_dtype_:"<<"kNumberTypeFloat"<<std::endl;
      return ExpandCompute<float>(inputs, outputs);
    case kNumberTypeInt8:
      std::cout<<"input_x_dtype_:"<<"kNumberTypeInt8"<<std::endl;
      return ExpandCompute<int8_t>(inputs, outputs);
    case kNumberTypeInt32:
      std::cout<<"input_x_dtype_:"<<"kNumberTypeInt32"<<std::endl;
      return ExpandCompute<int32_t>(inputs, outputs);
    case kNumberTypeUInt8:
      std::cout<<"input_x_dtype_:"<<"kNumberTypeUInt8"<<std::endl;
      return ExpandCompute<uint8_t>(inputs, outputs);
    default:
      std::cout<<"input_x_dtype_:"<<"default"<<std::endl;
      MS_LOG(EXCEPTION) << "Data type of input is not support, input data type is " << std::to_string(input_x_dtype_);
      return false;
  }
}

size_t ExpandCPUKernel::get_element_num(const std::vector<size_t> &shape) {
  std::cout<<"Expand_get_element_num--------------------------------------------------------"<<std::endl;
  std::cout<<"shape:"<<shape<<std::endl;
  size_t size = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    std::cout<<"shape[i]:"<<shape[i]<<std::endl;
    size *= shape[i];
  }
  std::cout<<"size:"<<size<<std::endl;
  return size;
}

template <typename T>
bool ExpandCPUKernel::ExpandCompute(const std::vector<AddressPtr> &inputs,
                                    const std::vector<AddressPtr> &outputs) {
  std::cout<<"Expand_ExpandCompute--------------------------------------------------------"<<std::endl;
  size_t rank = static_cast<size_t>(output_y_shape_.size());
  std::cout<<"rank:"<<rank<<std::endl;
  switch (rank) {
    case 0:
    {
    T v0 = *(reinterpret_cast<const T *>(inputs[0]->addr));
    T *value_out = reinterpret_cast<T *>(outputs[0]->addr);
    *(value_out) = v0;
    return true;
    }
    case 1:
      return ExpandCalculate<1, T>(inputs, outputs);
    case 2:
      return ExpandCalculate<2, T>(inputs, outputs);
    case 3:
      return ExpandCalculate<3, T>(inputs, outputs);
    case 4:
      return ExpandCalculate<4, T>(inputs, outputs);
    case 5:
      return ExpandCalculate<5, T>(inputs, outputs);
    case 6:
      return ExpandCalculate<6, T>(inputs, outputs);
    case 7:
      return ExpandCalculate<7, T>(inputs, outputs);
    case 8:
      return ExpandCalculate<8, T>(inputs, outputs);
    default:
      MS_LOG(EXCEPTION) << "Rank of output should expand than 8 but get " << std::to_string(rank);
      return false;
  }
}

template <size_t RANK, typename T>
bool ExpandCPUKernel::ExpandCalculate(const std::vector<AddressPtr> &inputs,
                                      const std::vector<AddressPtr> &outputs){
  std::cout<<"Expand_ExpandCalculate--------------------------------------------------------"<<std::endl;
  std::cout<<"input_x_shape_:"<<input_x_shape_<<std::endl;
  size_t input_x_element_num = get_element_num(input_x_shape_);
  std::cout<<"input_x_element_num:"<<input_x_element_num<<std::endl;
  std::cout<<"input_shape_:"<<input_shape_<<std::endl;
  size_t input_shape_element_num = get_element_num(input_shape_);
  std::cout<<"input_shape_element_num:"<<input_shape_element_num<<std::endl;
  std::cout<<"output_y_shape_:"<<output_y_shape_<<std::endl;
  size_t output_y_element_num = get_element_num(output_y_shape_);
  std::cout<<"output_y_element_num:"<<output_y_element_num<<std::endl;

  std::cout<<"Final_Expand_ExpandCalculate--------------------------------------------------------"<<std::endl;
  input_x_shape_.insert(input_x_shape_.begin(), IntToSize(RANK - input_x_shape_.size()), 1);
  std::cout<<"input_x_shape_:"<<input_x_shape_<<std::endl;
  input_x_bcast_.resize(RANK, kNoBroadcastValue);
  std::cout<<"input_x_bcast_:"<<input_x_bcast_<<std::endl;
  std::cout<<"RANK:"<<RANK<<std::endl;
  std::cout<<"input_shape_:"<<input_shape_<<std::endl;
  for (size_t i = 0; i < RANK; i++) {
    std::cout<<"input_x_shape_[i]:"<<input_x_shape_[i]<<std::endl;
    std::cout<<"input_shape_[i]:"<<input_shape_[i]<<std::endl;
    if (input_x_shape_[i] == input_shape_[i]) {
      continue;
    }
    if (input_x_shape_[i] == kNoBroadcastValue) {
      std::cout<<"input_x_bcast_[i]:"<<input_x_bcast_[i]<<std::endl;
      input_x_bcast_[i] = input_shape_[i];
    } else {
      MS_LOG(EXCEPTION) << "Broadcast not support, dim_x[" << std::to_string(i) << "]=" << std::to_string(input_x_shape_[i])
                        << ", dim_y[" << std::to_string(i) << "]=" << std::to_string(input_shape_[i]) << ".";
      return false;
    }
  }
  std::cout<<"input_x_shape_:"<<input_x_shape_<<std::endl;
  std::cout<<"input_shape_:"<<input_shape_<<std::endl;
  std::cout<<"input_x_bcast_:"<<input_x_bcast_<<std::endl;

  Eigen::TensorMap<Eigen::Tensor<T, 1>, Eigen::Aligned> input_x(static_cast<T *>(inputs[0]->addr),input_x_element_num);
  std::cout<<"input_x:"<<input_x<<std::endl;
  Eigen::TensorMap<Eigen::Tensor<T, 1>, Eigen::Aligned> input_shape(static_cast<T *>(inputs[1]->addr),input_shape_element_num);
  std::cout<<"input_shape:"<<input_shape<<std::endl;
  Eigen::TensorMap<Eigen::Tensor<T, 1>, Eigen::Aligned> output_y(static_cast<T *>(outputs[0]->addr),output_y_element_num);
  std::cout<<"output_y:"<<output_y<<std::endl;

  Eigen::DSizes<Eigen::DenseIndex, RANK> input_reshape;
//  std::cout<<"input_reshape:"<<input_reshape<<std::endl;
  Eigen::DSizes<Eigen::DenseIndex, RANK> output_shape;
//  std::cout<<"output_shape:"<<output_shape<<std::endl;
  Eigen::array<Eigen::DenseIndex, RANK> bcast;


  std::cout<<"input_x_shape_:"<<input_x_shape_<<std::endl;
  std::cout<<"output_y_shape_:"<<output_y_shape_<<std::endl;
  std::cout<<"input_x_bcast_:"<<input_x_bcast_<<std::endl;
  for (size_t i = 0; i < RANK; i++) {
    std::cout<<"input_x_shape_[i]:"<<input_x_shape_[i]<<std::endl;
    input_reshape[RANK - i - 1] = input_x_shape_[i];
    std::cout<<"output_y_shape_[i]:"<<output_y_shape_[i]<<std::endl;
    output_shape[RANK - i - 1] = output_y_shape_[i];
    std::cout<<"input_x_bcast_[i]:"<<input_x_bcast_[i]<<std::endl;
    bcast[RANK - i - 1] = input_x_bcast_[i];
  }
//  std::cout<<"input_reshape:"<<input_reshape<<std::endl;
//  std::cout<<"output_shape:"<<output_shape<<std::endl;
  std::cout<<"input_x:"<<input_x<<std::endl;
  std::cout<<"output_y:"<<output_y<<std::endl;
  output_y.reshape(output_shape) = input_x.reshape(input_reshape).broadcast(bcast);
  std::cout<<"output_y:"<<output_y<<std::endl;
  return true;
}

}  // namespace kernel
}  // namespace mindspore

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

#include "backend/kernel_compiler/cpu/non_zero_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kNonZeroInputsNum = 1;
constexpr size_t kNonZeroOutputsNum = 1;
constexpr size_t kNonZeroInputMinDim = 1;
constexpr size_t kNonZeroOutputsDim = 2;
}  // namespace

size_t get_element_num_non_Zero(const std::vector<size_t> &shape) {
  size_t size = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    size *= shape[i];
  }
  return size;
}

template <typename T>
size_t CountNonZero(const T *begin, const T *end) {
  if constexpr (std::is_same_v<T, bool>) {
    return std::accumulate(begin, end, 0);
  } else {
    return std::count_if(begin, end,
                         [](const T &val) {return val != static_cast<T>(0);});
  }
}

template <typename T>
void NonZeroCpuKernelMod<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  auto kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  std::vector<size_t> input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<size_t> output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  size_t num_axis = output_shape_[1];
  size_t non_zero_nums = output_shape_[1];
  std::cout<<num_axis<<std::endl;
  std::cout<<non_zero_nums<<std::endl;
  node_wpt_ = kernel_node;
  if (input_shape_.size() < kNonZeroInputMinDim) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of input should be greater than or equal to " << kNonZeroInputMinDim
                      << ", but got " << input_shape_.size() << ".";
  }
 
  if (output_shape_.size() != kNonZeroOutputsDim) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of output should be equal to " << kNonZeroOutputsDim
                      << ", but got " << output_shape_.size() << ".";
  }

  if (output_shape_[1] != input_shape_.size()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the axis 1 of output should be equal to " << input_shape_.size()
                      << ", but got " << output_shape_[1] << ".";
  }
}

template <typename T>
bool NonZeroCpuKernelMod<T>::Launch(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                                 const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kNonZeroInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kNonZeroOutputsNum, kernel_name_);
  const auto* input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto* output_addr = reinterpret_cast<int64_t*>(outputs[0]->addr);
  size_t elem_num = inputs[0]->size / sizeof(T);
  auto num_nonzero = CountNonZero<T>(input_addr, input_addr + elem_num);
//  auto num_axis = output_shape_[1];
  NonZeroCompute(input_addr, output_addr);
  std::vector<size_t> output_shape = {num_nonzero, num_axis};
  std::vector<TypeId> dtype = {AnfAlgo::GetOutputDeviceDataType(node_wpt_, 0)};
  AnfAlgo::SetOutputInferTypeAndShape(dtype, {output_shape}, node_wpt_.get());
  return true;
}

template <typename T>
bool NonZeroCpuKernelMod<T>::NonZeroCompute(const T* input, auto* output) {
//  size_t non_zero_nums = output_shape_[1];
  size_t non_zero_count = 0;
  size_t input_dim_size = input_shape_.size();
  auto input_0_Shape = AnfAlgo::GetInputDeviceShape(node_wpt_, 0);
  int input_element_num = get_element_num_non_Zero(input_0_Shape);
  std::vector<size_t> coordiate_values(input_dim_size, 0);
  for (int i = 0; i < input_element_num; i += 1) {
    if (input[i] != T(0)) {
      for (size_t j = 0; j < input_dim_size; j++) {
        output[non_zero_count + j * non_zero_nums] = coordiate_values[j];
      }
      non_zero_count++;
    }
    for (size_t idx = input_dim_size; idx >= 1; --idx) {
      if (coordiate_values[idx - 1] != input_shape_[idx - 1] - 1) {
        coordiate_values[idx - 1] = coordiate_values[idx - 1] + 1;
        break;
      }
      coordiate_values[idx - 1] = 0;
    }
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
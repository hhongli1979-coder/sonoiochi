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
constexpr size_t kInputNum = 1;
constexpr size_t kOutputNum = 1;
constexpr size_t kInputMinDim = 1;
constexpr size_t kOutputDim = 2;
}  // namespace

template <typename T>
void NonZeroCpuKernelMod<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  input_rank_ = input_shape_.size();
  node_wpt_ = kernel_node;

  if (input_shape_.size() < kInputMinDim) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of input should be greater than or equal to " << kInputMinDim
                      << ", but got " << input_shape_.size() << ".";
  }
 
  if (output_shape_.size() != kOutputDim) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of output should be equal to " << kOutputDim
                      << ", but got " << output_shape_.size() << ".";
  }

  if (output_shape_[1] != input_rank_) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the shape[1] of output should be equal to rank of input"
                      << ", but got output_shape[1]=" << output_shape_[1]
                      << " and x_rank=" << input_rank_ << ".";
  }
}

template <typename T>
bool NonZeroCpuKernelMod<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                    const std::vector<kernel::AddressPtr> &,
                                    const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  auto input_addr = reinterpret_cast<T *>(inputs[0]->addr);
  auto output_addr = reinterpret_cast<int64_t*>(outputs[0]->addr);

  size_t input_num = inputs[0]->size / sizeof(T);
  size_t non_zero_num = NonZeroCompute(input_addr, output_addr, input_num);

  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', node_wpt_(kernel_node) is expired. Error no: "
                      << node_ << ".";
  }
  std::vector<size_t> output_shape = {non_zero_num, input_rank_};
  std::vector<TypeId> dtype = {AnfAlgo::GetOutputDeviceDataType(node_, 0)};
  AnfAlgo::SetOutputInferTypeAndShape(dtype, {output_shape}, node_.get());

  return true;
}

template <typename T>
size_t NonZeroCpuKernelMod<T>::NonZeroCompute(const T* input, int64_t* output, size_t input_num) {
  size_t non_zero_count = 0;

  std::vector<size_t> dim_strides(input_rank_, 1);
  for(size_t i = input_rank_ - 1; i >= 1; --i) {
    dim_strides[i - 1] = dim_strides[i] * input_shape_[i];
  }

  for(size_t elem_i = 0; elem_i < input_num; ++elem_i) {
    if(input[elem_i] != static_cast<T>(0)) {
      size_t index = elem_i;
      for (size_t pos_j = 0; pos_j < input_rank_; ++pos_j) {
        output[non_zero_count * input_rank_ + pos_j] = index / dim_strides[pos_j];
        index %= dim_strides[pos_j];
      }
      non_zero_count++;
    }
  }

  return non_zero_count;
}
}  // namespace kernel
}  // namespace mindspore
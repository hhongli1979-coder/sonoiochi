/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "backend/kernel_compiler/cpu/gather_d_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
size_t get_element_num(const std::vector<size_t> &shape) {
  size_t size = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    size *= shape[i];
  }
  return size;
}
}  // namespace

template <typename T, typename I>
void GatherDCPUKernel<T, I>::InitKernel(const CNodePtr &kernel_node) {
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  index_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 2);

  if (input_shape_.size() != index_shape_.size()) {
    MS_LOG(EXCEPTION) << "Invalid shape size, shape size of input: " << input_shape_.size()
                      << ", and index: " << index_shape_.size() << " should be equal";
  }
  output_shape_ = index_shape_;
}

template <typename T, typename I>
void shard_gather(const T *input, const I *index, T *output, const size_t dim_before_axis,
                  const size_t dim_at_axis_input, const size_t dim_at_axis_output, const size_t dim_after_axis) {
  int dim_size = dim_at_axis_output * dim_after_axis;
  int dim_out = dim_at_axis_input * dim_after_axis;
  size_t num = dim_before_axis * dim_at_axis_output * dim_after_axis;
  auto task = [&](size_t start, size_t end) {
    for (size_t id = start; id < end; ++id) {
      size_t j_read = static_cast<size_t>(index[id]);
      size_t read_id = id / dim_size * dim_out + j_read * dim_after_axis + id % dim_after_axis;
      output[id] = input[read_id];
    }
  };
  CPUKernelUtils::ParallelFor(task, num);
}

template <typename T, typename I>
bool GatherDCPUKernel<T, I>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                    const std::vector<kernel::AddressPtr> & /*workspace*/,
                                    const std::vector<kernel::AddressPtr> &outputs) {
  size_t input_size = get_element_num(input_shape_) * sizeof(T);
  size_t index_size = get_element_num(index_shape_) * sizeof(I);
  size_t dim_size = sizeof(int);
  size_t output_size = get_element_num(output_shape_) * sizeof(T);

  if (inputs[0]->size != input_size || inputs[1]->size != dim_size || inputs[2]->size != index_size ||
      outputs[0]->size != output_size) {
    MS_LOG(EXCEPTION) << "invalid input or output data size!";
    return false;
  }
  auto input = reinterpret_cast<T *>(inputs[0]->addr);
  auto dim = reinterpret_cast<int32_t *>(inputs[1]->addr);
  auto index = reinterpret_cast<I *>(inputs[2]->addr);
  auto output = reinterpret_cast<T *>(outputs[0]->addr);
  int32_t input_rank = SizeToInt(input_shape_.size());

  if (dim[0] >= input_rank || dim[0] < -input_rank) {
    MS_LOG(EXCEPTION) << "The value of 'dim' should be in [" << -input_rank << ", " << input_rank
                      << "], but got: " << dim[0];
    return false;
  }
  if (dim[0] < 0) {
    dim[0] = static_cast<int>(dim[0] + input_rank);
  }
  // check index
  int max_index = SizeToInt(input_shape_[dim[0]]);
  index_size = get_element_num(index_shape_);
  for (size_t i = 0; i < index_size; ++i) {
    if (index[i] >= max_index || index[i] < -max_index) {
      MS_LOG(EXCEPTION) << "The value of index should be in [" << -max_index << ", " << max_index
                        << "], but got: " << index[i];
      return false;
    }
    if (index[i] < 0) {
      index[i] = max_index + index[i];
    }
  }

  size_t dims_[4] = {};
  size_t dim_before_axis = 1;
  for (int i = 0; i < dim[0]; ++i) {
    dim_before_axis *= output_shape_[i];
  }
  size_t dim_at_axis_input = input_shape_[dim[0]];
  size_t dim_at_axis_output = output_shape_[dim[0]];
  size_t dim_after_axis = 1;
  for (size_t i = static_cast<int>(dim[0]) + 1; i < output_shape_.size(); i++) {
    dim_after_axis *= output_shape_[i];
  }
  dims_[0] = dim_before_axis;
  dims_[1] = dim_at_axis_input;
  dims_[2] = dim_at_axis_output;
  dims_[3] = dim_after_axis;
  shard_gather(input, index, output, dims_[0], dims_[1], dims_[2], dims_[3]);
  return true;
}
}  // namespace kernel
}  // namespace mindspore

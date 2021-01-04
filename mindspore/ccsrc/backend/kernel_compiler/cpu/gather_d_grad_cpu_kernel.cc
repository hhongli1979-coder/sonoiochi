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
#include "backend/kernel_compiler/cpu/gather_d_grad_cpu_kernel.h"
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

template <typename I, typename T>
void GatherDGradCPUKernel<I, T>::InitKernel(const CNodePtr &kernel_node) {
  index_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  input_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  if (input_shape_ != index_shape_) {
    MS_LOG(EXCEPTION) << "Invalid shape size, input and index shape should be equal";
  }
  axis_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, DIM);
  output_shape_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
}

template <typename T, typename S>
void shard_gather_grad(const T *index, const S *grad, S *output, const size_t dim_before_axis,
                       const size_t dim_at_axis_input, const size_t dim_at_axis_output, const size_t dim_after_axis) {
  int dim_size = dim_at_axis_input * dim_after_axis;
  int dim_out = dim_at_axis_output * dim_after_axis;
  size_t num = dim_before_axis * dim_at_axis_input * dim_after_axis;
  auto task = [&](size_t start, size_t end) {
    for (size_t id = start; id < end; ++id) {
      size_t j_read = static_cast<size_t>(index[id]);
      size_t read_id = id / dim_size * dim_out + j_read * dim_after_axis + id % dim_after_axis;
      output[read_id] += grad[id];
    }
  };
  CPUKernelUtils::ParallelFor(task, num);
}

template <typename I, typename T>
bool GatherDGradCPUKernel<I, T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> & /*workspace*/,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  size_t input_size = get_element_num(input_shape_) * sizeof(T);
  size_t index_size = get_element_num(index_shape_) * sizeof(I);
  size_t output_size = get_element_num(output_shape_) * sizeof(T);
  if (inputs[0]->size != index_size || inputs[1]->size != input_size || outputs[0]->size != output_size) {
    MS_LOG(EXCEPTION) << "invalid input or output data size!";
    return false;
  }

  auto index = reinterpret_cast<I *>(inputs[0]->addr);
  auto input = reinterpret_cast<T *>(inputs[1]->addr);
  auto out = reinterpret_cast<T *>(outputs[0]->addr);

  int output_rank = SizeToInt(output_shape_.size());
  if (axis_ >= output_rank || axis_ < -output_rank) {
    MS_LOG(EXCEPTION) << "The value of 'axis_' should be in [" << -output_rank << ", " << output_rank
                      << "], but got: " << axis_;
    return false;
  }

  if (axis_ < 0) {
    axis_ = axis_ + SizeToInt(output_shape_.size());
  }

  // check index
  index_size = get_element_num(index_shape_);
  int max_index = SizeToInt(output_shape_[axis_]);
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
  auto out_size = get_element_num(output_shape_);
  memset_s(out, out_size * sizeof(T), 0x00, out_size * sizeof(T));

  size_t dims_[4] = {};
  size_t dim_before_axis = 1;
  for (int i = 0; i < axis_; ++i) {
    dim_before_axis *= output_shape_[i];
  }
  size_t dim_at_axis_input = input_shape_[axis_];
  size_t dim_at_axis_output = output_shape_[axis_];
  size_t dim_after_axis = 1;
  for (size_t i = static_cast<int>(axis_) + 1; i < output_shape_.size(); i++) {
    dim_after_axis *= output_shape_[i];
  }
  dims_[0] = dim_before_axis;
  dims_[1] = dim_at_axis_input;
  dims_[2] = dim_at_axis_output;
  dims_[3] = dim_after_axis;
  shard_gather_grad(index, input, out, dims_[0], dims_[1], dims_[2], dims_[3]);
  return true;
}
}  // namespace kernel
}  // namespace mindspore

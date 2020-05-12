/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_UNSORTED_SEGMENT_SUM_GPU_KERNEL_H
#define MINDSPORE_UNSORTED_SEGMENT_SUM_GPU_KERNEL_H

#include <vector>
#include "kernel/gpu/gpu_kernel.h"
#include "kernel/gpu/gpu_kernel_factory.h"
#include "kernel/gpu/cuda_impl/unsorted_segment_sum_impl.cuh"
#include "include/cuda_runtime_api.h"

namespace mindspore {
namespace kernel {
template <typename T>
class UnsortedSegmentSumGpuKernel : public GpuKernel {
public:
  UnsortedSegmentSumGpuKernel() : data_size_(sizeof(T)), indices_size_(sizeof(int)), output_size_(sizeof(T)), workspace_size_(0) {}
  ~UnsortedSegmentSumGpuKernel() = default;
  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }
 
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, uintptr_t stream_ptr) override {
    VARIABLE_NOT_USED(workspace);
    T *data = GetDeviceAddress<T>(inputs, 0);
    int *segment_ids = GetDeviceAddress<int>(inputs, 1);
    T *output = GetDeviceAddress<T>(outputs, 0);
    size_t output_size = (num_segments_ * data_size_ / input_outer_dims_size) * (sizeof(T));
    FillDeviceArray(output_size / sizeof(T), output, 0.f, reinterpret_cast<cudaStream_t>(stream_ptr));
    output_outer_dims_size = num_segments_;
    CalUnsortedSegmentSum(data_size_ / sizeof(T), data, segment_ids, input_outer_dims_size / (sizeof(int)), output_outer_dims_size, output, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }
 
  bool Init(const CNodePtr &kernel_node) override {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 2) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but UnsortedSegmentSum needs 2 inputs.";
      return false;
    }
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (output_num != 1) {
      MS_LOG(ERROR) << "Output number is " << output_num << ", but UnsortedSegmentSum needs 1 output.";
      return false;
    }
    auto data_shapes_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    input_outer_dims_size = data_shapes_[0] * (sizeof(T));
    for (size_t i = 0; i < data_shapes_.size(); i++) {
      data_size_ *= data_shapes_[i];
    }
    auto indices_shapes_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    for (size_t i = 0; i < indices_shapes_.size(); i++) {
      indices_size_ *= indices_shapes_[i];
    }
    auto output_shapes_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
    for (size_t i = 0; i < output_shapes_.size(); i++) {
      output_size_ *= output_shapes_[i];
    }
    num_segments_ = GetValue<int>(AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("num_segments"));
    InitSizeLists();
    return true;
  }

protected:
  void InitSizeLists() override {
    input_size_list_.push_back(data_size_);
    input_size_list_.push_back(indices_size_);
    output_size_list_.push_back(output_size_);
    return;
  }
 
private:
  size_t data_size_;
  size_t indices_size_;
  size_t output_size_;
  size_t workspace_size_;
  int num_segments_;
  int input_outer_dims_size;
  int output_outer_dims_size;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore
#endif

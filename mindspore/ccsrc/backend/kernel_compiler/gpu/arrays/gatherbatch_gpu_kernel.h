/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_GATHERBATCH_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_GATHERBATCH_GPU_KERNEL_H_

#include <vector>
#include <algorithm>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/gatherbatch.cuh"
#include "backend/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
class GatherBatchGpuFwdKernel : public GpuKernel {
 public:
  GatherBatchGpuFwdKernel() { ResetResource(); }
  ~GatherBatchGpuFwdKernel() = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    VARIABLE_NOT_USED(workspace);
    T *input_addr = GetDeviceAddress<T>(inputs, 0);
    S *indices_addr = GetDeviceAddress<S>(inputs, 1);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);
    auto input_dim1 = input_shapes_[IntToSize(axis_)];

    MS_EXCEPTION_IF_NULL(input_addr);
    MS_EXCEPTION_IF_NULL(indices_addr);
    GatherBatch(input_addr, indices_addr, output_addr, dims_[0], dims_[1], dims_[2], input_dim1, batchsize_,
                input_batch_num_, indice_batch_num_, output_batch_num_, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }
  bool Init(const CNodePtr &kernel_node) override {
    kernel_node_ = kernel_node;
    InitResource();
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num == 2) {
      MS_LOG(INFO) << " GatherBatchGpuFwdKernel running in Normal Mode.";
    } else {
      MS_LOG(EXCEPTION) << "Argument number is " << input_num << ", but GatherBatchGpuFwdKernel needs 2.";
    }
    input_shapes_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    indices_shapes_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    output_shapes_ = AnfAlgo::GetOutputInferShape(kernel_node, 0);
    axis_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "axis"));
    batch_ = static_cast<int>(GetAttr<int64_t>(kernel_node, "batch"));
    batchsize_ = 1;
    for (int i = 0; i < batch_; i++){
        batchsize_ *= input_shapes_[i];
    }

    input_shapes_ = std::vector<size_t>(input_shapes_.begin() + batch_, input_shapes_.end());
    indices_shapes_ = std::vector<size_t>(indices_shapes_.begin() + batch_, indices_shapes_.end());
    output_shapes_ = std::vector<size_t>(output_shapes_.begin() + batch_, output_shapes_.end());

    int dims = SizeToInt(input_shapes_.size());
    if (axis_ < -dims || axis_ >= dims) {
      MS_LOG(ERROR) << "axis must be in the range [-rank, rank)";
      return false;
    }
    for (size_t i = 0; i < input_shapes_.size(); i++) {
      input_batch_num_ *= input_shapes_[i];
    }
    for (size_t i = 0; i < indices_shapes_.size(); i++) {
      indice_batch_num_ *= indices_shapes_[i];
    }
    for (size_t i = 0; i < output_shapes_.size(); i++) {
      output_batch_num_ *= output_shapes_[i];
    }
    Reshape();
    InitSizeLists();
    return true;
  }
  void ResetResource() noexcept override {
    input_shapes_.clear();
    indices_shapes_.clear();
    output_shapes_.clear();
    std::fill(dims_, dims_ + 3, 0);
    axis_ = 0;
    batch_ = 0;
    batchsize_ = 0;
    input_batch_num_ = 1;
    indice_batch_num_ = 1;
    output_batch_num_ = 1;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    size_t size = AnfAlgo::TensorSizeInByte<T>(input_shapes_);
    input_size_list_.push_back(size * batchsize_);
    size = AnfAlgo::TensorSizeInByte<T>(indices_shapes_);
    input_size_list_.push_back(size * batchsize_);
    size = AnfAlgo::TensorSizeInByte<T>(output_shapes_);
    output_size_list_.push_back(size * batchsize_);
  }

 private:
  void Reshape() {
    if (axis_ < 0) {
      axis_ = axis_ + SizeToInt(input_shapes_.size());
    }
    size_t dim_before_axis = 1;
    for (size_t i = 0; i < std::min(IntToSize(axis_), output_shapes_.size()); i++) {
      dim_before_axis *= output_shapes_[i];
    }
    size_t dim_of_indices = 1;
    for (size_t i = 0; i < indices_shapes_.size(); i++) {
      dim_of_indices *= indices_shapes_[i];
    }
    size_t dim_after_indices = 1;
    for (size_t i = IntToSize(axis_) + indices_shapes_.size(); i < output_shapes_.size(); i++) {
      dim_after_indices *= output_shapes_[i];
    }

    dims_[0] = dim_before_axis;
    dims_[1] = dim_of_indices;
    dims_[2] = dim_after_indices;
    return;
  }

  std::vector<size_t> input_shapes_;
  std::vector<size_t> indices_shapes_;
  std::vector<size_t> output_shapes_;
  size_t dims_[3] = {};
  int64_t axis_;
  int64_t batch_;
  int input_batch_num_;
  int indice_batch_num_;
  int output_batch_num_;
  int batchsize_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_GATHERBATCH_GPU_KERNEL_H_

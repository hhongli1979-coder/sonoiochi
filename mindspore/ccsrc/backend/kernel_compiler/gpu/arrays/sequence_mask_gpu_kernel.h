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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SEQUENCE_MASK_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SEQUENCE_MASK_GPU_KERNEL_H_

#include "backend/kernel_compiler/gpu/cuda_impl/sequence_mask_impl.cuh"

#include <cuda_runtime.h>

#include <vector>

#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
class SequenceMaskGpuKernel : public GpuKernel {
 public:
  SequenceMaskGpuKernel() : lengths_size_(1), lengths_rank_(-1), output_last_dim_(-1), max_output_size_(-1) {}
  ~SequenceMaskGpuKernel() = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *lengths_device_address = GetDeviceAddress<T>(inputs, 0);
    int *maxlen_device_address = GetDeviceAddress<int>(inputs, 1);
    S *output_device_address = GetDeviceAddress<S>(outputs, 0);
    size_t *output_last_dim_device_address = GetDeviceAddress<size_t>(workspace, 0);

    std::cerr << "launching kernel, T and S are: " << typeid(T).name() << ", " << typeid(S).name() << std::endl;
    CalSequenceMask(lengths_device_address, lengths_size_, maxlen_device_address, output_device_address,
                    output_last_dim_device_address, max_output_size_, reinterpret_cast<cudaStream_t>(stream_ptr));

    CHECK_CUDA_RET_WITH_ERROR(cudaMemcpyAsync(&output_last_dim_, output_last_dim_device_address,
                                              sizeof(size_t), cudaMemcpyDeviceToHost,
                                              reinterpret_cast<cudaStream_t>(stream_ptr)),
                              "Failed to copy real output shape from gpu.");

    // this is just temporarily here
    PostExecute();

    return true;
  }

  void PostExecute() {
    std::vector<TypeId> types = {AnfAlgo::GetOutputInferDataType(c_node_ptr_, 0)};
    input_shape_.push_back(output_last_dim_);
    std::vector<std::vector<size_t>> shapes = {{input_shape_}};
    AnfAlgo::SetOutputInferTypeAndShape(types, shapes, c_node_ptr_.get());
  }

  bool Init(const CNodePtr &kernel_node) override {
    size_t input_count = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_count != 2) {
      MS_LOG(EXCEPTION) << input_count << " inputs were provided, but SequenceMaskGpuKernel expects 2.";
    }

    input_shape_ = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    lengths_rank_ = input_shape_.size();
    for (const int &e : input_shape_) {
      lengths_size_ *= e;
    }

    max_output_size_ = GetAttr<int>(kernel_node, "max_output_size");

    c_node_ptr_ = kernel_node;

    InitSizeLists();

    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(lengths_size_ * sizeof(T));
    input_size_list_.push_back(sizeof(int));
    output_size_list_.push_back(max_output_size_);

    // this op outputs a nd tensor, this is enough space to hold the shape
    workspace_size_list_.push_back(sizeof(size_t));
  }

 private:
  CNodePtr c_node_ptr_;
  std::vector<size_t> input_shape_;
  int lengths_size_;
  int lengths_rank_;
  size_t output_last_dim_;
  int max_output_size_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SEQUENCE_MASK_GPU_KERNEL_H_

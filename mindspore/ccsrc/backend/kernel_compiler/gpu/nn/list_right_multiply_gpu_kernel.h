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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_LIST_RIGHT_MULTIPLY_GPU_KERNEL_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_LIST_RIGHT_MULTIPLY_GPU_KERNEL_H_

#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/list_right_multiply_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kShapeMinimumNum = 2;
}  // namespace

template <typename T>
class ListRightMultiplyGpuKernel : public GpuKernel {
 public:
  ListRightMultiplyGpuKernel() : da_size_(0), dx_size_(0), db_size_(0), num_blocks_(0), num_dim_(0) {}

  ~ListRightMultiplyGpuKernel() override = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *da = GetDeviceAddress<T>(inputs, 0);
    T *dx = GetDeviceAddress<T>(inputs, 1);
    T *db = GetDeviceAddress<T>(outputs, 0);
    // clear output memory
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemsetAsync(db, 0, db_size_, static_cast<cudaStream_t>(stream_ptr)),
                                       "Call cudaMemsetAsync failed");
    ListRightMultiplyOp(da, dx, db, num_blocks_, num_dim_);
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (input_num != 2 || output_num != 1) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", and Output number is " << output_num
                    << ", but ListRightMultiply need 2 inputs and 1 output.";
    }

    da_size_ = sizeof(T);
    dx_size_ = sizeof(T);
    db_size_ = sizeof(T);

    auto da_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    if (da_shape.size() < kShapeMinimumNum) {
      MS_LOG(ERROR) << "da_shape should have two contens at least";
      return false;
    }
    num_blocks_ = da_shape[0];
    num_dim_ = da_shape[1];
    for (size_t i = 0; i < da_shape.size(); ++i) {
      da_size_ *= da_shape[i];
    }

    auto dx_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    for (size_t i = 0; i < dx_shape.size(); ++i) {
      dx_size_ *= dx_shape[i];
    }

    auto db_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    for (size_t i = 0; i < db_shape.size(); ++i) {
      db_size_ *= db_shape[i];
    }

    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(da_size_);
    input_size_list_.push_back(dx_size_);
    output_size_list_.push_back(db_size_);
  }

 private:
  size_t da_size_;
  size_t dx_size_;
  size_t db_size_;

  int num_blocks_;
  int num_dim_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_LIST_RIGHT_MULTIPLY_GPU_KERNEL_H_

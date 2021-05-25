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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_JACOBI_RIGHT_MULTIPLY_GPU_KERNEL_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_JACOBI_RIGHT_MULTIPLY_GPU_KERNEL_H_

#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/jacobi_right_multiply_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kShapeMinimumNum = 2;
}  // namespace

template <typename T>
class JacobiRightMultiplyGpuKernel : public GpuKernel {
 public:
  JacobiRightMultiplyGpuKernel()
      : dp_size_(0),
        dj_size_(0),
        d_indices_size_(0),
        d_residual_size_(0),
        num_residual_(0),
        num_dim_j_(0),
        num_dim_p_(0),
        indices_dim_(0) {}

  ~JacobiRightMultiplyGpuKernel() override = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *dp = GetDeviceAddress<T>(inputs, 0);
    T *dj = GetDeviceAddress<T>(inputs, 1);
    long *d_indices = GetDeviceAddress<long>(inputs, 2);
    T *d_residual = GetDeviceAddress<T>(outputs, 0);
    // clear output memory
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemsetAsync(d_residual, 0, d_residual_size_, static_cast<cudaStream_t>(stream_ptr)),
      "Call cudaMemsetAsync failed");
    JacobiRightMultiplyOp(dp, dj, d_indices, d_residual, num_residual_, num_dim_j_, num_dim_p_, indices_dim_);
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (input_num != 3 && output_num != 1) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", and Output number is " << output_num
                    << ", but JacobiRightMultiply need 3 inputs and 1 output.";
      return false;
    }

    dp_size_ = sizeof(T);
    dj_size_ = sizeof(T);
    d_indices_size_ = sizeof(int);
    d_residual_size_ = sizeof(T);

    auto dp_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    if (dp_shape.size() < kShapeMinimumNum) {
      MS_LOG(ERROR) << "dp_shape should have two contents at least";
      return false;
    }
    num_dim_p_ = dp_shape[1];
    for (size_t i = 0; i < dp_shape.size(); ++i) {
      dp_size_ *= dp_shape[i];
    }

    auto dj_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    if (dj_shape.size() < kShapeMinimumNum) {
      MS_LOG(ERROR) << "dj_shape should have two contents at least";
      return false;
    }
    num_residual_ = dj_shape[1];
    num_dim_j_ = dj_shape[0];
    for (size_t i = 0; i < dj_shape.size(); ++i) {
      dj_size_ *= dj_shape[i];
    }

    auto d_indices_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
    if (d_indices_shape.size() < kShapeMinimumNum) {
      MS_LOG(ERROR) << "d_indices_shape should have two contents at least";
      return false;
    }
    indices_dim_ = d_indices_shape[1];
    for (size_t i = 0; i < d_indices_shape.size(); ++i) {
      d_indices_size_ *= d_indices_shape[i];
    }

    auto d_residual_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    for (size_t i = 0; i < d_residual_shape.size(); ++i) {
      d_residual_size_ *= d_residual_shape[i];
    }

    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(dp_size_);
    input_size_list_.push_back(dj_size_);
    input_size_list_.push_back(d_indices_size_);
    output_size_list_.push_back(d_residual_size_);
  }

 private:
  size_t dp_size_;
  size_t dj_size_;
  size_t d_indices_size_;
  size_t d_residual_size_;

  int num_residual_;
  int num_dim_j_;
  int num_dim_p_;
  int indices_dim_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_JACOBI_RIGHT_MULTIPLY_GPU_KERNEL_H_

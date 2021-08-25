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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_JACOBI_LEFT_MULTIPLY_GPU_KERNEL_H_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_JACOBI_LEFT_MULTIPLY_GPU_KERNEL_H_

#include <vector>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/jacobi_left_multiply_impl.cuh"
#include "runtime/device/gpu/cuda_driver.h"

namespace mindspore {
namespace kernel {
constexpr int kMinimumNum = 2;
constexpr int kJacobiMinimumNum = 4;

template <typename T>
class JacobiLeftMultiplyGpuKernel : public GpuKernel {
 public:
  JacobiLeftMultiplyGpuKernel()
      : d_indices_size_(0),
        d_residual_size_(0),
        dj_size_(0),
        d_jtr_size_(0),
        jtr_res_size_(0),
        num_residual_(0),
        num_dim_p_(0),
        num_dim_j_(0),
        num_p_(0),
        indices_dim_(0) {}

  ~JacobiLeftMultiplyGpuKernel() override = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    T *d_residual = GetDeviceAddress<T>(inputs, 1);
    T *dj = GetDeviceAddress<T>(inputs, 2);
    T *jtr_res = GetDeviceAddress<T>(outputs, 0);
    // clear output memory
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemsetAsync(jtr_res, 0, jtr_res_size_, static_cast<cudaStream_t>(stream_ptr)), "Call cudaMemsetAsync failed");
    JacobiLeftMultipleOp(d_residual, dj, jtr_res, num_residual_, num_dim_p_, num_dim_j_, num_p_, indices_dim_);
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
    if (input_num != 4 || output_num != 1) {
      MS_LOG(ERROR) << "Input number is : " << input_num << " and Output number is : " << output_num
                    << ", but JacobiLeftMultiply need 4 inputs and 1 output";
      return false;
    }

    d_indices_size_ = sizeof(int);
    d_residual_size_ = sizeof(T);
    dj_size_ = sizeof(T);
    d_jtr_size_ = sizeof(T);
    jtr_res_size_ = sizeof(T);

    auto d_indices_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
    if (d_indices_shape.size() < kMinimumNum) {
      MS_LOG(ERROR) << "d_indices_shape should have two contents at least";
      return false;
    }
    indices_dim_ = d_indices_shape[1];
    for (size_t i = 0; i < d_indices_shape.size(); ++i) {
      d_indices_size_ *= d_indices_shape[i];
    }

    auto d_residual_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
    for (size_t i = 0; i < d_residual_shape.size(); ++i) {
      d_residual_size_ *= d_residual_shape[i];
    }

    auto dj_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
    if (dj_shape.size() < kJacobiMinimumNum) {
      MS_LOG(ERROR) << "dj_shape should have four contents at least";
      return false;
    }
    num_dim_j_ = dj_shape[0];
    num_residual_ = dj_shape[1];
    for (size_t i = 0; i < dj_shape.size(); ++i) {
      dj_size_ *= dj_shape[i];
    }

    auto d_jtr_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 3);
    if (d_jtr_shape.size() < kMinimumNum) {
      MS_LOG(ERROR) << "jtr_shape should have two contents at least";
      return false;
    }
    num_dim_p_ = d_jtr_shape[1];
    for (size_t i = 0; i < d_jtr_shape.size(); ++i) {
      d_jtr_size_ *= d_jtr_shape[i];
    }

    auto jtr_res_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
    if (jtr_res_shape.size() < kMinimumNum) {
      MS_LOG(ERROR) << "jtr_res_shape should have two contents at least";
      return false;
    }
    num_p_ = jtr_res_shape[1];
    for (size_t i = 0; i < jtr_res_shape.size(); ++i) {
      jtr_res_size_ *= jtr_res_shape[i];
    }

    InitSizeLists();
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(d_indices_size_);
    input_size_list_.push_back(d_residual_size_);
    input_size_list_.push_back(dj_size_);
    input_size_list_.push_back(d_jtr_size_);
    output_size_list_.push_back(jtr_res_size_);
  }

 private:
  size_t d_indices_size_;
  size_t d_residual_size_;
  size_t dj_size_;
  size_t d_jtr_size_;
  size_t jtr_res_size_;

  int num_residual_;
  int num_dim_p_;
  int num_dim_j_;
  int num_p_;
  int indices_dim_;

  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_JACOBI_LEFT_MULTIPLY_GPU_KERNEL_H_

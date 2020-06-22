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

#ifndef MINDSPORE_CCSRC_KERNEL_GPU_NN_DROPOUT_GRAD_KERNEL_H_
#define MINDSPORE_CCSRC_KERNEL_GPU_NN_DROPOUT_GRAD_KERNEL_H_

#include <vector>
#include "kernel/gpu/gpu_kernel.h"
#include "kernel/gpu/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T>
class DropoutGradGpuKernel : public GpuKernel {
 public:
  DropoutGradGpuKernel()
      : cudnn_handle_(nullptr),
        is_null_input_(false),
        cudnn_data_type_(CUDNN_DATA_FLOAT),
        reserve_size_(0),
        state_size_(0),
        keep_prob_(1.0),
        state_init_(false),
        dropout_desc_(nullptr),
        dy_desc_(nullptr),
        dx_desc_(nullptr) {}

  ~DropoutGradGpuKernel() override { DestroyResource(); };

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    auto dy = GetDeviceAddress<T>(inputs, 0);
    auto reserve = GetDeviceAddress<T>(inputs, 1);
    auto state = GetDeviceAddress<T>(inputs, 2);
    auto dx = GetDeviceAddress<T>(outputs, 0);

    if (!state_init_) {
      CHECK_CUDNN_RET_WITH_EXCEPT(
        cudnnRestoreDropoutDescriptor(dropout_desc_, cudnn_handle_, 1.0 - keep_prob_, state, state_size_, 0.0),
        "cudnnRestoreDropoutDescriptor failed");
      state_init_ = true;
    }

    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnDropoutBackward(cudnn_handle_, dropout_desc_, dy_desc_, dy, dx_desc_, dx, reserve, reserve_size_),
      "cudnnDropoutForward failed.");
    return true;
  }
  bool Init(const CNodePtr &kernel_node) override {
    InitResource();
    cudnn_data_type_ = GetCudnnDataType(TypeIdLabel(AnfAlgo::GetInputDeviceDataType(kernel_node, 0)));
    keep_prob_ = GetValue<float>(AnfAlgo::GetCNodePrimitive(kernel_node)->GetAttr("keep_prob"));

    auto input_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    is_null_input_ = CHECK_NULL_INPUT(input_shape);
    if (is_null_input_) {
      return true;
    }

    std::vector<int> shape;
    ShapeNdTo4d(input_shape, &shape);
    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnSetTensor4dDescriptor(dy_desc_, CUDNN_TENSOR_NCHW, cudnn_data_type_, shape[0], shape[1], shape[2], shape[3]),
      "SetTensor4dDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnSetTensor4dDescriptor(dx_desc_, CUDNN_TENSOR_NCHW, cudnn_data_type_, shape[0], shape[1], shape[2], shape[3]),
      "SetTensor4dDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(cudnnDropoutGetReserveSpaceSize(dy_desc_, &reserve_size_),
                                "cudnnDropoutGetStatesSize failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(cudnnDropoutGetStatesSize(cudnn_handle_, &state_size_),
                                "cudnnDropoutGetStatesSize failed");
    InitSizeLists();
    return true;
  }

 protected:
  void InitResource() override {
    cudnn_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();
    CHECK_CUDNN_RET_WITH_EXCEPT(cudnnCreateTensorDescriptor(&dy_desc_), "cudnnCreateTensorDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(cudnnCreateTensorDescriptor(&dx_desc_), "cudnnCreateTensorDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(cudnnCreateDropoutDescriptor(&dropout_desc_), "cudnnCreateDropoutDescriptor failed");
  }
  void InitSizeLists() override {
    if (is_null_input_) {
      return;
    }
    size_t input_size = 0;
    CHECK_CUDNN_RET_WITH_EXCEPT(cudnnGetTensorSizeInBytes(dy_desc_, &input_size), "cudnnGetTensorSizeInBytes failed");
    input_size_list_.push_back(input_size);
    input_size_list_.push_back(reserve_size_);
    input_size_list_.push_back(state_size_);
    output_size_list_.push_back(input_size);
  }

 private:
  void DestroyResource() noexcept {
    CHECK_CUDNN_RET_WITH_ERROR(cudnnDestroyDropoutDescriptor(dropout_desc_), "cudnnDestroyDropoutDescriptor failed");
    CHECK_CUDNN_RET_WITH_ERROR(cudnnDestroyTensorDescriptor(dx_desc_), "cudnnDestroyTensorDescriptor failed");
    CHECK_CUDNN_RET_WITH_ERROR(cudnnDestroyTensorDescriptor(dy_desc_), "cudnnDestroyTensorDescriptor failed");
  }

  cudnnHandle_t cudnn_handle_;
  bool is_null_input_;
  cudnnDataType_t cudnn_data_type_;
  size_t reserve_size_;
  size_t state_size_;
  float keep_prob_;
  bool state_init_;
  cudnnDropoutDescriptor_t dropout_desc_;
  cudnnTensorDescriptor_t dy_desc_;
  cudnnTensorDescriptor_t dx_desc_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_GPU_NN_DROPOUT_GRAD_KERNEL_H_

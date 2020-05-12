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

#ifndef MINDSPORE_SIGMOID_GRAD_GPU_KERNEL_H
#define MINDSPORE_SIGMOID_GRAD_GPU_KERNEL_H

#include <vector>
#include "kernel/gpu/gpu_kernel.h"
#include "kernel/gpu/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
template <typename T>
class SigmoidGradGpuKernel : public GpuKernel {
public:
  SigmoidGradGpuKernel() : cudnn_handle_(device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle()),
                           input_size_(0),
                           output_size_(0),
                           workspace_size_(0) {
                             cudnnCreateTensorDescriptor(&input_descriptor_);
                             cudnnCreateTensorDescriptor(&output_descriptor_);
                             cudnnCreateTensorDescriptor(&x_desc_);
                             cudnnCreateTensorDescriptor(&dy_desc_);
                             cudnnCreateActivationDescriptor(&activation_desc_);
                           }
  ~SigmoidGradGpuKernel() {
    cudnnDestroyActivationDescriptor(activation_desc_);
    cudnnDestroyTensorDescriptor(dy_desc_);
    cudnnDestroyTensorDescriptor(x_desc_);
    cudnnDestroyTensorDescriptor(output_descriptor_);
   cudnnDestroyTensorDescriptor(input_descriptor_);
  }

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, uintptr_t stream_ptr) override {
    void *x = GetDeviceAddress<void *>(workspace, 0);
    void *y = GetDeviceAddress<void *>(inputs, 0);
    void *dy = GetDeviceAddress<void *>(inputs, 1);
    void *dx = GetDeviceAddress<void *>(outputs, 0);

    const float alpha = 1;
    const float beta = 0;
    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnActivationBackward(cudnn_handle_, activation_desc_, &alpha,  input_descriptor_, y, dy_desc_, dy, x_desc_, x, &beta, output_descriptor_, dx),
      "cudnnActivationBackward failed");
    return true;
  }

  bool Init(const CNodePtr &kernel_node) override {
    size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
    if (input_num != 2) {
      MS_LOG(ERROR) << "Input number is " << input_num << ", but SigmoidGrad needs 2 inputs.";
      return false;
    }
    auto output = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    mode_ = CUDNN_ACTIVATION_SIGMOID;
    int batch_size = output.size() < 4 ? 1 : (size_t)output[output.size() - 4];
    int channel_size = output.size() < 3 ? 1 : (size_t)output[output.size() - 3];
    int height = (size_t)output[output.size() - 2];
    int width = (size_t)output[output.size() - 1];

    cudnnDataType_t cudnn_data_type  = CUDNN_DATA_FLOAT;
    if(std::is_same<T, float>::value) {
      cudnn_data_type = CUDNN_DATA_FLOAT;
    } else if (std::is_same<T, int>::value) {
      cudnn_data_type = CUDNN_DATA_INT32;
    } else if (std::is_same<T, half>::value) {
      cudnn_data_type = CUDNN_DATA_HALF;
    } else{
      MS_LOG(ERROR) << "the datatype of sigmoidgrad should be one of float, int32, or half";
      return false;
    }
    CHECK_CUDNN_RET_WITH_EXCEPT(cudnnSetActivationDescriptor(activation_desc_, mode_, CUDNN_PROPAGATE_NAN, 0.0), "SetActivationDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnSetTensor4dDescriptor(input_descriptor_, CUDNN_TENSOR_NCHW, cudnn_data_type, batch_size, channel_size, height, width),
      "SetTensor4dDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnSetTensor4dDescriptor(dy_desc_, CUDNN_TENSOR_NCHW, cudnn_data_type, batch_size, channel_size, height, width),
      "SetTensor4dDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnSetTensor4dDescriptor(x_desc_, CUDNN_TENSOR_NCHW, cudnn_data_type, batch_size, channel_size, height, width),
      "SetTensor4dDescriptor failed");
    CHECK_CUDNN_RET_WITH_EXCEPT(
      cudnnSetTensor4dDescriptor(output_descriptor_, CUDNN_TENSOR_NCHW, cudnn_data_type, batch_size, channel_size, height, width),
      "SetTensor4dDescriptor failed");
    InitSizeLists();
    return true;
  }

protected:
  void InitSizeLists() override {
    cudnnGetTensorSizeInBytes(input_descriptor_, reinterpret_cast<size_t *>(&input_size_));
    MS_LOG(INFO) << "SigmoidGradGpuFwdKernel input_descriptor_ size is " << input_size_;
    input_size_list_.push_back(input_size_);

    cudnnGetTensorSizeInBytes(x_desc_, reinterpret_cast<size_t *>(&input_size_));
    MS_LOG(INFO) << "SigmoidGradGpuFwdKernel x_desc_ size is " << input_size_;
    input_size_list_.push_back(input_size_);

    cudnnGetTensorSizeInBytes(dy_desc_, reinterpret_cast<size_t *>(&input_size_));
    MS_LOG(INFO) << "SigmoidGradGpuFwdKernel dy_desc_ size is " << input_size_;
    input_size_list_.push_back(input_size_);

    cudnnGetTensorSizeInBytes(output_descriptor_, reinterpret_cast<size_t *>(&output_size_));
    MS_LOG(INFO) << "SigmoidGradGpuFwdKernel output_descriptor_ size is " << output_size_;
    output_size_list_.push_back(output_size_);

    workspace_size_ = input_size_;
    MS_LOG(INFO) << "SigmoidGradGpuFwdKernel workspace size is " << workspace_size_;
    workspace_size_list_.push_back(workspace_size_);
    return;
  }

  cudnnHandle_t cudnn_handle_;
  cudnnActivationDescriptor_t activation_desc_;
  cudnnActivationMode_t mode_;
  cudnnTensorDescriptor_t input_descriptor_;
  cudnnTensorDescriptor_t output_descriptor_;
  cudnnTensorDescriptor_t dy_desc_;
  cudnnTensorDescriptor_t x_desc_;
  
 private:
  size_t input_size_;
  size_t output_size_;
  size_t workspace_size_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore
#endif

/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BIAS_ADD_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BIAS_ADD_GPU_KERNEL_H_
#include <cuda_runtime_api.h>
#include <string>
#include <algorithm>
#include <memory>
#include <vector>
#include <utility>
#include <map>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "mindspore/core/ops/bias_add.h"
namespace mindspore {
namespace kernel {
class BiasAddGpuKernelMod : public NativeGpuKernelMod {
 public:
  BiasAddGpuKernelMod() { Reset(); }
  ~BiasAddGpuKernelMod() override { DestroyResource(); }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    VARIABLE_NOT_USED(workspace);
    VARIABLE_NOT_USED(stream_ptr);
    if (kernel_func_) {
      return kernel_func_(this, inputs, workspace, outputs, stream_ptr);
    }
    return false;
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;
  bool Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) override;
  std::vector<KernelAttr> GetOpSupport() override;

 protected:
  bool CreateResource() {
    cudnn_handle_ = device::gpu::GPUDeviceManager::GetInstance().GetCudnnHandle();
    CHECK_CUDNN_RET_FLAG(kernel_name_, cudnnCreateTensorDescriptor(&x_desc_), "cudnnCreateTensorDescriptor failed");
    CHECK_CUDNN_RET_FLAG(kernel_name_, cudnnCreateTensorDescriptor(&b_desc_), "cudnnCreateTensorDescriptor failed");
    CHECK_CUDNN_RET_FLAG(kernel_name_, cudnnCreateOpTensorDescriptor(&op_desc_),
                         "cudnnCreateOpTensorDescriptor failed");
    return true;
  }

  void DestroyResource() noexcept override {
    cudnnDestroyOpTensorDescriptor(op_desc_);
    cudnnDestroyTensorDescriptor(b_desc_);
    cudnnDestroyTensorDescriptor(x_desc_);
  }
  bool InitSizeLists() {
    size_t x_size, b_size;
    CHECK_CUDNN_RET_FLAG(kernel_name_, cudnnGetTensorSizeInBytes(x_desc_, &x_size),
                         "cudnnGetTensorSizeInBytes failed.");
    CHECK_CUDNN_RET_FLAG(kernel_name_, cudnnGetTensorSizeInBytes(b_desc_, &b_size),
                         "cudnnGetTensorSizeInBytes failed.");
    input_size_list_.push_back(x_size);
    input_size_list_.push_back(b_size);
    output_size_list_.push_back(x_size);
    return true;
  }
  void Reset() {
    cudnn_data_type_ = CUDNN_DATA_FLOAT;
    is_null_input_ = false;
    is_input_dynamic_shape_ = false;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs, void *stream_ptr) {
    VARIABLE_NOT_USED(workspace);
    VARIABLE_NOT_USED(stream_ptr);
    if (is_null_input_) {
      return true;
    }

    T *x_addr = GetDeviceAddress<T>(inputs, 0);
    T *b_addr = GetDeviceAddress<T>(inputs, 1);
    T *output_addr = GetDeviceAddress<T>(outputs, 0);
    const float alpha = 1;
    const float beta = 0;
    CHECK_CUDNN_RET_FLAG(kernel_name_,
                         cudnnOpTensor(cudnn_handle_, op_desc_, &alpha, x_desc_, x_addr, &alpha, b_desc_, b_addr, &beta,
                                       x_desc_, output_addr),
                         "cudnnOpTensor failed");
    return true;
  }

 private:
  cudnnHandle_t cudnn_handle_{nullptr};
  cudnnDataType_t cudnn_data_type_{CUDNN_DATA_FLOAT};
  cudnnTensorDescriptor_t x_desc_{nullptr};
  cudnnTensorDescriptor_t b_desc_{nullptr};
  cudnnOpTensorDescriptor_t op_desc_{nullptr};
  bool is_null_input_{false};
  mindspore::Format format_{-1};
  bool is_input_dynamic_shape_{false};
  using bias_add_func = std::function<bool(BiasAddGpuKernelMod *, const std::vector<AddressPtr> &,
                                           const std::vector<AddressPtr> &, const std::vector<AddressPtr> &, void *)>;
  bias_add_func kernel_func_{nullptr};
  static std::vector<std::pair<KernelAttr, BiasAddGpuKernelMod::bias_add_func>> kernel_attr_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_BIAS_ADD_GPU_KERNEL_H_

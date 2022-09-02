/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_DYNAMIC_SHAPE_HELPER_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_DYNAMIC_SHAPE_HELPER_H_
#include <vector>
#include <map>
#include <string>
#include <utility>
#include <algorithm>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_class/helper_base.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/layer_norm_grad_grad_impl.cuh"

namespace mindspore {
namespace cukernel {
template <typename T>
class TensorShapeHelperGpuKernel : public GpuKernelHelperBase {
 public:
  explicit TensorShapeHelperGpuKernel(const std::string &kernel_name, const uint32_t &device_id)
      : GpuKernelHelperBase(kernel_name, device_id) {
    is_null_input_ = false;
  }

  virtual ~TensorShapeHelperGpuKernel() = default;

  int CalMemSize(const std::vector<std::vector<int64_t>> &input_shapes,
                 const std::vector<std::vector<int64_t>> &output_shapes) override {
    ResetResource();
    auto input_shape = input_shapes[kIndex0];
    is_null_input_ = CHECK_SHAPE_NULL(input_shape, kernel_name_, "input");

    input_size_ = SizeOf(input_shape);
    for (auto x : input_shape) {
      output_shape_.push_back(static_cast<int64_t>(x));
    }
    output_size_ = output_shape_.size();
    input_size_list_.push_back(input_size_ * sizeof(T));
    output_size_list_.push_back(output_size_ * sizeof(int64_t));

    return 0;
  }

  int Process(const std::vector<void *> &input_ptrs, const std::vector<void *> &output_ptrs,
              const std::vector<void *> &work_ptrs, void *cuda_stream) override {
    if (is_null_input_) {
      return 0;
    }

    int64_t *output_device_address = nullptr;
    int flag = GetDeviceAddress<int64_t>(output_ptrs, kIndex0, kernel_name_, &output_device_address);
    if (flag != 0) {
      return flag;
    }
    size_t output_shape_size = output_shape_.size() * sizeof(int64_t);
    CHECK_CUDA_RET_WITH_ERROR_NOTRACE(
      cudaMemcpyAsync(output_device_address, output_shape_.data(), output_shape_size, cudaMemcpyHostToDevice,
                      reinterpret_cast<cudaStream_t>(cuda_stream)),
      "cudaMemcpyAsync output_shape failed");
    return 0;
  }

  void ResetResource() override {
    input_size_ = 0;
    output_size_ = 0;
    is_null_input_ = false;
    output_shape_.clear();
    input_size_list_.clear();
    output_size_list_.clear();
    work_size_list_.clear();
  }

 private:
  size_t input_size_;
  size_t output_size_;
  bool is_null_input_;
  std::vector<int64_t> output_shape_;
};
}  // namespace cukernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_CLASS_DYNAMIC_SHAPE_HELPER_HELPER_H_

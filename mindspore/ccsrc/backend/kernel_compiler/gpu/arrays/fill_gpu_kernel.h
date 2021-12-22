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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAY_FILL_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAY_FILL_GPU_KERNEL_H_

#include <cuda_runtime_api.h>
#include <vector>
#include <functional>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/cuda_impl/fill_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T, typename S>
class FillGpuFwdKernel : public GpuKernel {
 public:
  FillGpuFwdKernel() : input_size_(0), output_size_(0), is_null_input_(false) {}
  ~FillGpuFwdKernel() override = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; }
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; }
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    S *value = GetDeviceAddress<S>(inputs, 2);
    S *output = GetDeviceAddress<S>(outputs, 0);
    // Fill output with value
    FillDevbyDev(output_size_ / sizeof(S), output, value, reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }
  bool Init(const CNodePtr &kernel_node) override {
    kernel_node_ = kernel_node;
    auto out_shape = AnfAlgo::GetOutputRealDeviceShapeIfExist(kernel_node, 0);
    auto input_shape_shape = AnfAlgo::GetInputRealDeviceShapeIfExist(kernel_node, 0);
    is_null_input_ = CHECK_NULL_INPUT(out_shape);
    if (is_null_input_) {
      MS_LOG(WARNING) << "For 'FillGpuKernel', input is null.";
      InitSizeLists();
      return true;
    }
    output_size_ = std::accumulate(out_shape.begin(), out_shape.end(), sizeof(S), std::multiplies<size_t>());
    input_size_ =
      std::accumulate(input_shape_shape.begin(), input_shape_shape.end(), sizeof(T), std::multiplies<size_t>());
    InitSizeLists();
    return true;
  }
  void ResetResource() noexcept override {
    input_size_ = 0;
    output_size_ = 0;
    is_null_input_ = false;
    input_size_list_.clear();
    output_size_list_.clear();
    workspace_size_list_.clear();
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(sizeof(kMetaTypeTypeType));
    input_size_list_.push_back(input_size_);
    input_size_list_.push_back(sizeof(S));
    output_size_list_.push_back(output_size_);
  }

 private:
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;

  size_t input_size_;
  size_t output_size_;
  bool is_null_input_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAY_FILL_GPU_KERNEL_H_

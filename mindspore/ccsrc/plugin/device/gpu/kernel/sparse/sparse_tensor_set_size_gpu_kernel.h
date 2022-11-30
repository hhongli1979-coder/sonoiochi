/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SET_SIZE_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SET_SIZE_GPU_KERNEL_H_

#include <curand_kernel.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <unordered_map>
#include <vector>
#include <utility>
#include <map>
#include <string>
#include <algorithm>
#include <unordered_set>
#include <cstdint>

#include "mindspore/core/ops/set_size.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/setsize_impl.cuh"
#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
class SetSizeGpuKernelMod : public NativeGpuKernelMod {
 public:
  SetSizeGpuKernelMod() = default;
  ~SetSizeGpuKernelMod() override = default;

  std::vector<KernelAttr> GetOpSupport() override;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  using SetSizeLaunchFunc =
    std::function<bool(SetSizeGpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;
  static std::vector<std::pair<KernelAttr, SetSizeLaunchFunc>> func_list_;
  SetSizeLaunchFunc kernel_func_;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    cuda_stream_ = stream_ptr;
    return kernel_func_(this, inputs, workspace, outputs);
  }
  bool IndicesValid(int64_t n, const std::vector<int64_t> &indices_t);

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs,
             const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) override;

  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);

  ShapeVector output_shape_;
  ShapeVector shape_;
  bool validate_indices_{true};
  void *cuda_stream_{nullptr};
  size_t dims_{0};
  std::string kernel_name_;
  size_t vals_num_{0};
  size_t output_size_ = 1;
  std::vector<int64_t> dst_shape_;
  int64_t *shape_t_{nullptr};
  int64_t *indices_t_{nullptr};
  int32_t *output_t_{nullptr};
  size_t size_of_value_;
  std::vector<int64_t> strides_;
  cudaStream_t stream_ptr_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SET_SIZE_GPU_KERNEL_H_

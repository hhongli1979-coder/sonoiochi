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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_LOWER_BOUND_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_LOWER_BOUND_GPU_KERNEL_H_

#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include <functional>
#include <map>
#include "mindspore/core/ops/lower_bound.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
namespace mindspore {
namespace kernel {
class LowerBoundGpuKernelMod : public NativeGpuKernelMod {
 public:
  LowerBoundCpuKernelMod() { ResetResource(); }
  ~LowerBoundCpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  bool Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &) override;
  
  std::vector<KernelAttr> GetOpSupport() override;

  void ResetResource() noexcept {
    sorted_x_shape_ = 1;
    values_shape_ = 1;
    output_shape_ = 1;
    sorted_x_num_ = 0;
    values_num_ = 0;
    output_num_ = 0;
    input_size_list_.clear();
    output_size_list_.clear();
  }

 protected:
   void InitSizeLists() {
    input_size_list_.clear();
    output_size_list_.clear();
    input_size_list_.push_back(input_size);
    output_size_list_.push_back(input_size);
  }

 private:
  template <typename I, typename O>
  bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &outputs);
  using LowerBoundFunc = std::function<bool(LowerBoundGpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                                            const std::vector<kernel::AddressPtr> &)>;
  static std::vector<std::pair<KernelAttr, LowerBoundFunc>> func_list_;
  LowerBoundFunc kernel_func_{};
  std::vector<size_t> sorted_x_shape_;
  std::vector<size_t> values_shape_;
  std::vector<size_t> output_shape_;
  size_t sorted_x_num_;
  size_t values_num_;
  size_t output_num_;bool upper_{false};
  bool is_null_input_{false};
  void *cuda_stream_{nullptr};
  BaseOperatorPtr kernel_ptr_{nullptr};
  std::optional<bool> is_input_dynamic_shape_{};
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_LOWER_BOUND_GPU_KERNEL_H_

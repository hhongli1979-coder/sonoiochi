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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_XDIVY_XLOGY_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_XDIVY_XLOGY_GPU_KERNEL_H_

#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include <functional>
#include <utility>
#include <map>
#include "mindspore/core/ops/xdivy.h"
#include "mindspore/core/ops/xlogy.h"
#include "abstract/utils.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/factory/ms_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/xdivy_xlogy_impl.cuh"

namespace mindspore {
namespace kernel {
class XdivyGpuKernelMod : public NativeGpuKernelMod {
 public:
  XdivyGpuKernelMod() { ResetResource(); }
  ~XdivyGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    stream_ptr_ = stream_ptr;
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  std::vector<KernelTensorPtr> GetOutputs() override { return outputs_; }

  std::vector<KernelAttr> GetOpSupport() override;

  void ResetResource() noexcept {
    is_null_input_ = false;
    input_size_list_.clear();
    output_size_list_.clear();
  }

 protected:
  void InitSizeLists() {
    input_size_list_.clear();
    output_size_list_.clear();
    int64_t x_size_ = input_elements_ * t_size_;
    int64_t y_size_ = input_elements_ * t_size_;
    int64_t output_size_ = input_elements_ * t_size_;
    int64_t workspace_size_ = sizeof(float);
    input_size_list_.push_back(x_size_);
    input_size_list_.push_back(y_size_);
    output_size_list_.push_back(output_size_);
    workspace_size_list_.push_back(workspace_size_);
  }

 private:
  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);
  using XdivyFunc = std::function<bool(XdivyGpuKernelMod *, const std::vector<AddressPtr> &,
                                       const std::vector<AddressPtr> &, const std::vector<AddressPtr> &)>;

 private:
  int64_t x_size_{4};
  int64_t y_size_{4};
  int64_t output_size_{4};
  int64_t t_size_{4};
  int64_t input_elements_;
  bool is_null_input_{false};
  BaseOperatorPtr kernel_ptr_{nullptr};
  void *stream_ptr_{nullptr};
  std::string kernel_name_{"Xdivy"};
  std::vector<KernelTensorPtr> outputs_ = {};
  XdivyFunc kernel_func_{};
  std::optional<bool> is_input_dynamic_shape_{};
  static std::vector<std::pair<KernelAttr, XdivyFunc>> func_list_;
};

class XlogyGpuKernelMod : public NativeGpuKernelMod {
 public:
  XlogyGpuKernelMod() { ResetResource(); }
  ~XlogyGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    if (is_null_input_) {
      return true;
    }
    stream_ptr_ = stream_ptr;
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  std::vector<KernelTensorPtr> GetOutputs() override { return outputs_; }
  std::vector<KernelAttr> GetOpSupport() override;

  void ResetResource() noexcept {
    is_null_input_ = false;
    input_size_list_.clear();
    output_size_list_.clear();
  }

 protected:
  void InitSizeLists() {
    input_size_list_.clear();
    output_size_list_.clear();
    int64_t x_size_ = input_elements_ * t_size_;
    int64_t y_size_ = input_elements_ * t_size_;
    int64_t output_size_ = input_elements_ * t_size_;
    int64_t workspace_size_ = sizeof(float);
    input_size_list_.push_back(x_size_);
    input_size_list_.push_back(y_size_);
    output_size_list_.push_back(output_size_);
    workspace_size_list_.push_back(workspace_size_);
  }

 private:
  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);
  using XlogyFunc = std::function<bool(XlogyGpuKernelMod *, const std::vector<AddressPtr> &,
                                       const std::vector<AddressPtr> &, const std::vector<AddressPtr> &)>;

 private:
  int64_t x_size_{4};
  int64_t y_size_{4};
  int64_t output_size_{4};
  int64_t t_size_{4};
  int64_t input_elements_;
  bool is_null_input_{false};
  BaseOperatorPtr kernel_ptr_{nullptr};
  void *stream_ptr_{nullptr};
  std::string kernel_name_{"Xlogy"};
  std::vector<KernelTensorPtr> outputs_ = {};
  XlogyFunc kernel_func_{};
  std::optional<bool> is_input_dynamic_shape_{};
  static std::vector<std::pair<KernelAttr, XlogyFunc>> func_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_NN_ADDSIGN_GPU_KERNEL_H_

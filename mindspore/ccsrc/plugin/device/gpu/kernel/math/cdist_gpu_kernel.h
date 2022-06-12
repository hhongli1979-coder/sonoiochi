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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_CDIST_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_CDIST_GPU_KERNEL_H_
#include <vector>
#include <string>
#include <memory>
#include <utility>
#include <algorithm>
#include <functional>
#include <map>
#include "mindspore/core/ops/cdist.h"
#include "abstract/utils.h"
#include "plugin/factory/ms_factory.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cdist_impl.cuh"

namespace mindspore {
namespace kernel {
class CdistGpuKernelMod : public NativeGpuKernelMod {
 public:
  CdistGpuKernelMod() { ResetResource(); }
  ~CdistGpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *cuda_stream) override {
    if (is_null_input_) {
      return true;
    }
    cuda_stream_ = cuda_stream;
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

 protected:
  void ResetResource() noexcept {
    is_null_input_ = false;
    batch_ = 0;
    r0_ = 0;
    r1_ = 0;
    m_ = 0;
    p_ = 0;
    x_size_ = 0;
    y_size_ = 0;
    input_size_list_.clear();
    output_size_list_.clear();
  }

  void InitSizeLists() {
    size_t x_size = x_size_ * unit_size_;
    size_t y_size = y_size_ * unit_size_;
    size_t out_size = out_size_ * unit_size_;
    input_size_list_.push_back(x_size);
    input_size_list_.push_back(y_size);
    output_size_list_.push_back(out_size);
  }

  std::vector<KernelAttr> GetOpSupport() override;

 private:
  template <typename T>
  bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                    const std::vector<AddressPtr> &outputs);
  using CdistFunc =
    std::function<bool(CdistGpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;

 private:
  int64_t batch_;
  int64_t r0_;
  int64_t m_;
  int64_t r1_;
  double p_ = 2;
  size_t x_size_;
  size_t y_size_;
  size_t out_size_;
  size_t thread_num_;
  void *in_data0_;
  void *in_data1_;
  void *out_data_;

  size_t unit_size_{1};
  size_t input_elements_;
  CdistFunc kernel_func_{};
  bool is_null_input_{false};
  void *cuda_stream_{nullptr};
  std::optional<bool> is_input_dynamic_shape_ = {};
  static std::vector<std::pair<KernelAttr, CdistFunc>> func_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_ARRAYS_CDIST_GPU_KERNEL_H_

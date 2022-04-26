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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_MATH_FFT_WITH_SIZE_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_MATH_FFT_WITH_SIZE_GPU_KERNEL_H_

#include <vector>
#include <string>
#include <memory>
#include <algorithm>
#include <functional>
#include <cufft.h>
#include <cublas_v2.h>
#include "mindspore/core/ops/fft_with_size.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"

namespace mindspore {
namespace kernel {
class FFTWithSizeGpuKernelMod : public NativeGpuKernelMod {
 public:
  FFTWithSizeGpuKernelMod()
    : rank_(1),
      is_inverse_(false),
      is_real_(false),
      norm_type_("forward"),
      cufft_plan_(0),
      cufft_type_(CUFFT_C2C),
      cufft_direction_(CUFFT_FORWARD),
      scale_plan_(nullptr),
      scale_factor_(1.0),
      output_items_(0),
      input_size_(0),
      output_size_(0),
      workspace_size_(0),
      kernel_name_("FFTWithSize") {}
  ~FFTWithSizeGpuKernelMod() override {
    if (cufft_plan_ != 0) {
      cufftDestroy(cufft_plan_);
    }
    if (scale_plan_ != nullptr) {
      cublasDestroy_v2(scale_plan_);
    }
  };

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  bool Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
              const std::vector<KernelTensorPtr> &outputs,
              const std::map<uint32_t, tensor::TensorPtr> &others = std::map<uint32_t, tensor::TensorPtr>()) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

  std::vector<KernelAttr> GetOpSupport() override;

 private:
  bool CheckIODataType(const std::vector<KernelTensorPtr> &inputs, const std::vector<KernelTensorPtr> &outputs);
  bool CheckIODataShape(const std::vector<KernelTensorPtr> &inputs, const std::vector<KernelTensorPtr> &outputs);
  bool CalMemSizeOfIOData(const std::vector<KernelTensorPtr> &inputs, const std::vector<KernelTensorPtr> &outputs);
  bool MakeCufftPlan(const std::vector<KernelTensorPtr> &inputs, const std::vector<KernelTensorPtr> &outputs);
  int64_t rank_;
  bool is_inverse_;  // 0: forward, 1: inverse
  bool is_real_;
  std::string norm_type_;  // forward, backward, ortho
  // std::vector<int> dims_;  // TODO: permute?
  // std::vector<int> ss_;  // TODO: padding?

  cufftHandle cufft_plan_;
  cufftType cufft_type_;
  int cufft_direction_;
  cublasHandle_t scale_plan_;
  double scale_factor_;
  int output_items_;

  size_t input_size_;
  size_t output_size_;
  size_t workspace_size_;
  std::string kernel_name_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_MATH_FFT_WITH_SIZE_GPU_KERNEL_H_

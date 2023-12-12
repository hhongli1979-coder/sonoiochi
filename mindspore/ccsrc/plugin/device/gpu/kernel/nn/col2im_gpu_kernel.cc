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

#include "plugin/device/gpu/kernel/nn/col2im_gpu_kernel.h"
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/col2im_impl.cuh"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kCol2ImInputsNum = 6;
constexpr int kPaddingDirection = 2;
}  // namespace

void Col2ImFwdGpuKernelMod::ResetResource() noexcept {
  batch_size_ = 0;
  channels_ = 0;
  out_height_ = 0;
  out_width_ = 0;
  in_height_ = 0;
  in_width_ = 0;
  pad_height_ = 0;
  pad_width_ = 0;
  kernel_height_ = 0;
  kernel_width_ = 0;
  stride_height_ = 0;
  stride_width_ = 0;
  dilation_height_ = 0;
  dilation_width_ = 0;
  is_null_input_ = false;
  output_size_list_.clear();
  workspace_size_list_.clear();
}

template <typename T, typename S>
bool Col2ImFwdGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &workspace,
                                         const std::vector<KernelTensor *> &outputs) {
  T *input_addr = GetDeviceAddress<T>(inputs, kIndex0);
  T *output_addr = GetDeviceAddress<T>(outputs, kIndex0);
  Col2Im<T, S>(input_addr, batch_size_, channels_, out_height_, out_width_, in_height_, in_width_, kernel_height_,
               kernel_width_, pad_height_, pad_width_, stride_height_, stride_width_, dilation_height_, dilation_width_,
               output_addr, reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

bool Col2ImFwdGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int Col2ImFwdGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  ResetResource();
  int ret = KernelMod::Resize(inputs, outputs);
  if (ret != 0) {
    return ret;
  }
  if (inputs.size() != kCol2ImInputsNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' input size must be equal 6.";
    return KRET_RESIZE_FAILED;
  }
  auto input_shape = inputs[kIndex0]->GetShapeVector();
  auto output_shape = outputs[kIndex0]->GetShapeVector();
  batch_size_ = static_cast<uint32_t>(input_shape[kIndex0]);
  channels_ = static_cast<uint32_t>(input_shape[kIndex1]);
  out_height_ = static_cast<uint32_t>(output_shape[kIndex2]);
  out_width_ = static_cast<uint32_t>(output_shape[kIndex3]);

  auto kernel_size = inputs[kIndex2]->GetValueWithCheck<std::vector<int64_t>>();
  auto dilation = inputs[kIndex3]->GetValueWithCheck<std::vector<int64_t>>();
  auto padding = inputs[kIndex4]->GetValueWithCheck<std::vector<int64_t>>();
  auto stride = inputs[kIndex5]->GetValueWithCheck<std::vector<int64_t>>();

  pad_height_ = static_cast<uint32_t>(padding[kIndex0]);
  pad_width_ = static_cast<uint32_t>(padding[kIndex1]);
  kernel_height_ = static_cast<uint32_t>(kernel_size[kIndex0]);
  kernel_width_ = static_cast<uint32_t>(kernel_size[kIndex1]);
  stride_height_ = static_cast<uint32_t>(stride[kIndex0]);
  stride_width_ = static_cast<uint32_t>(stride[kIndex1]);
  dilation_height_ = static_cast<uint32_t>(dilation[kIndex0]);
  dilation_width_ = static_cast<uint32_t>(dilation[kIndex1]);
  in_height_ = static_cast<uint32_t>(
    (out_height_ + kPaddingDirection * pad_height_ - (dilation_height_ * (kernel_height_ - 1) + 1)) / stride_height_ +
    1);
  in_width_ = static_cast<uint32_t>(
    (out_width_ + kPaddingDirection * pad_width_ - (dilation_width_ * (kernel_width_ - 1) + 1)) / stride_width_ + 1);
  return KRET_OK;
}

#define Col2Im_GPU_REG(INPUT, T, S)                                      \
  KernelAttr()                                                           \
    .AddInputAttr(INPUT)                               /* x */           \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* output_size */ \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* kernel_size */ \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* dilation */    \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* padding */     \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64) /* stride */      \
    .AddOutputAttr(INPUT),                                               \
    &Col2ImFwdGpuKernelMod::LaunchKernel<T, S>

std::vector<std::pair<KernelAttr, Col2ImFwdGpuKernelMod::Col2ImFunc>> Col2ImFwdGpuKernelMod::func_list_ = {
  {Col2Im_GPU_REG(kNumberTypeFloat16, half, float)},
  {Col2Im_GPU_REG(kNumberTypeFloat32, float, float)},
  {Col2Im_GPU_REG(kNumberTypeFloat64, double, double)},
  {Col2Im_GPU_REG(kNumberTypeComplex64, utils::Complex<float>, utils::Complex<float>)},
  {Col2Im_GPU_REG(kNumberTypeComplex128, utils::Complex<double>, utils::Complex<double>)}};

std::vector<KernelAttr> Col2ImFwdGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, Col2ImFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Col2Im, Col2ImFwdGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

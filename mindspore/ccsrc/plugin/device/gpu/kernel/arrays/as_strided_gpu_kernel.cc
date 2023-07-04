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

#include "plugin/device/gpu/kernel/arrays/as_strided_gpu_kernel.h"
#include <functional>
#include <utility>
#include <string>
#include <algorithm>
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/as_strided_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr int kAsStridesInputsNum = 1;
constexpr int kAsStridedOutputsNum = 1;
}  // namespace

std::vector<std::pair<KernelAttr, AsStridedGpuKernelMod::AsStridedLaunchFunc>>
  AsStridedGpuKernelMod::as_strided_func_list_ = {
    {KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
     &AsStridedGpuKernelMod::LaunchKernel<int8_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
     &AsStridedGpuKernelMod::LaunchKernel<int16_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
     &AsStridedGpuKernelMod::LaunchKernel<int32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
     &AsStridedGpuKernelMod::LaunchKernel<int64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
     &AsStridedGpuKernelMod::LaunchKernel<half>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
     &AsStridedGpuKernelMod::LaunchKernel<float>},
    {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
     &AsStridedGpuKernelMod::LaunchKernel<double>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
     &AsStridedGpuKernelMod::LaunchKernel<uint8_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
     &AsStridedGpuKernelMod::LaunchKernel<uint16_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
     &AsStridedGpuKernelMod::LaunchKernel<uint32_t>},
    {KernelAttr().AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
     &AsStridedGpuKernelMod::LaunchKernel<uint64_t>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
     &AsStridedGpuKernelMod::LaunchKernel<utils::Complex<float>>},
    {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
     &AsStridedGpuKernelMod::LaunchKernel<utils::Complex<double>>}};

std::vector<KernelAttr> AsStridedGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    as_strided_func_list_.begin(), as_strided_func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, AsStridedGpuKernelMod::AsStridedLaunchFunc> &pair) { return pair.first; });
  return support_list;
}

bool AsStridedGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  MS_EXCEPTION_IF_NULL(base_operator->GetPrim());
  kernel_name_ = base_operator->GetPrim()->name();
  // Check the inputs and outputs num.
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kAsStridesInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kAsStridedOutputsNum, kernel_name_);

  // Check the kernel attr.
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }

  // Get kernel launch function.
  kernel_launch_func_ = as_strided_func_list_[index].second;
  return true;
}

/*
int AsStridedGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs,
                                  const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KernelMod::Resize(base_operator, inputs, outputs, inputsOnHost);
  if (ret != KRET_OK) {
    return ret;
  }

  auto input = inputs.at(kIndex0);
  MS_EXCEPTION_IF_NULL(input);
  auto input_shape = input->GetShapeVector();
  MS_EXCEPTION_IF_CHECK_FAIL((input_shape.size() > LongToSize(batch_rank_)),
                             "The input shape should be larger than batch rank.");
  batch_size_ = 1;
  for (size_t i = 0; i < LongToSize(batch_rank_); ++i) {
    batch_size_ *= LongToSize(input_shape[i]);
  }
  input_size_ = 1;
  for (size_t i = LongToSize(batch_rank_); i < input_shape.size(); ++i) {
    input_size_ *= LongToSize(input_shape[i]);
  }
  if (input_size_ == 0) {
    MS_LOG(ERROR) << kernel_name_ << "input size should should be larger than 0, but got: " << input_size_;
    return KRET_RESIZE_FAILED;
  }

  // Get the output size of each batch.
  auto output = outputs.at(kIndex0);
  MS_EXCEPTION_IF_NULL(output);
  auto output_shape = output->GetShapeVector();
  MS_EXCEPTION_IF_CHECK_FAIL((output_shape.size() > LongToSize(batch_rank_)),
                             "The output shape should be larger than batch rank.");
  output_size_ = 1;
  for (size_t i = LongToSize(batch_rank_); i < output_shape.size(); ++i) {
    output_size_ *= LongToSize(output_shape[i]);
  }

  if (output_size_ / input_size_ != input_size_) {
    MS_LOG(ERROR) << kernel_name_ << " resize failed, input size: " << input_size_ << ", output size: " << output_size_
                  << ", batch size: " << batch_size_;
    return KRET_RESIZE_FAILED;
  }
  MS_LOG(DEBUG) << kernel_name_ << " input size: " << input_size_ << ", output size: " << output_size_
                << ", batch size: " << batch_size_;
  return KRET_OK;
}
*/

template <typename DataType>
bool AsStridedGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                         const std::vector<AddressPtr> &workspace,
                                         const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  if (input_storage_info_ == nullptr) {
    MS_LOG(WARNING) << "input_storage_info_ is nullptr";
    return false;
  }

  const auto &output_shape = input_storage_info_->shape;
  const auto &strides = input_storage_info_->strides;

  auto input_ptr = GetDeviceAddress<DataType>(inputs, kIndex0);
  MS_EXCEPTION_IF_NULL(input_ptr);
  auto output_ptr = GetDeviceAddress<DataType>(outputs, kIndex0);
  MS_EXCEPTION_IF_NULL(output_ptr);

  CalAsStrided(input_size_, input_ptr, output_ptr, output_shape, strides, reinterpret_cast<cudaStream_t>(stream_ptr));
  return true;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, AsStrided, AsStridedGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

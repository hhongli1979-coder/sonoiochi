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

#include "plugin/device/gpu/kernel/arrays/fill_v2_gpu_kernel.h"
#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include "kernel/common_utils.h"
#include "mindspore/core/abstract/utils.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/fill_v2_impl.cuh"

namespace mindspore {
namespace kernel {
bool FillV2GpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel data type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int FillV2GpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  if (auto ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  output_shape_ = outputs.at(kIndex0)->GetShapeVector();
  output_size_ = SizeToLong(SizeOf(output_shape_));
  return KRET_OK;
}

template <typename DataType>
bool FillV2GpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &workspace,
                                      const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  if (output_size_ == 0) {
    return true;
  }
  cuda_stream_ = reinterpret_cast<cudaStream_t>(stream_ptr);
  DataType *input_ptr = GetDeviceAddress<DataType>(inputs, kIndex1);
  DataType *output_ptr = GetDeviceAddress<DataType>(outputs, kIndex0);
  auto status = FillV2(output_size_, input_ptr, output_ptr, device_id_, cuda_stream_);
  CHECK_CUDA_STATUS(status, kernel_name_);
  return true;
}

#define FILL_V2_GPU_REG(MS_T, T)                      \
  KernelAttr()                                        \
    .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64) \
    .AddInputAttr(kObjectTypeNumber, MS_T)            \
    .AddOutputAttr(MS_T),                             \
    &FillV2GpuKernelMod::LaunchKernel<T>

template <typename T>
using Complex = mindspore::utils::Complex<T>;

std::vector<std::pair<KernelAttr, FillV2GpuKernelMod::FillV2LaunchFunc>> FillV2GpuKernelMod::func_list_ = {
  {FILL_V2_GPU_REG(kNumberTypeBool, bool)},
  {FILL_V2_GPU_REG(kNumberTypeInt8, int8_t)},
  {FILL_V2_GPU_REG(kNumberTypeInt16, int16_t)},
  {FILL_V2_GPU_REG(kNumberTypeInt32, int32_t)},
  {FILL_V2_GPU_REG(kNumberTypeInt64, int64_t)},
  {FILL_V2_GPU_REG(kNumberTypeUInt8, uint8_t)},
  {FILL_V2_GPU_REG(kNumberTypeUInt16, uint16_t)},
  {FILL_V2_GPU_REG(kNumberTypeUInt32, uint32_t)},
  {FILL_V2_GPU_REG(kNumberTypeUInt64, uint64_t)},
  {FILL_V2_GPU_REG(kNumberTypeFloat16, half)},
  {FILL_V2_GPU_REG(kNumberTypeFloat32, float)},
  {FILL_V2_GPU_REG(kNumberTypeFloat64, double)},
  {FILL_V2_GPU_REG(kNumberTypeComplex64, Complex<float>)},
  {FILL_V2_GPU_REG(kNumberTypeComplex128, Complex<double>)}};

std::vector<KernelAttr> FillV2GpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, FillV2GpuKernelMod::FillV2LaunchFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, FillV2, FillV2GpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

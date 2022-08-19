/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/gpu/kernel/math/addv2_gpu_kernel.h"

namespace mindspore {
namespace kernel {
template <typename T>
using Complex = mindspore::utils::Complex<T>;
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeUInt8),
  AddV2GpuKernelMod, uint8_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeUInt16),
  AddV2GpuKernelMod, uint16_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeUInt32).AddInputAttr(kNumberTypeUInt32).AddOutputAttr(kNumberTypeUInt32),
  AddV2GpuKernelMod, uint32_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeUInt64).AddInputAttr(kNumberTypeUInt64).AddOutputAttr(kNumberTypeUInt64),
  AddV2GpuKernelMod, uint64_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8),
  AddV2GpuKernelMod, int8_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16),
  AddV2GpuKernelMod, int16_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
  AddV2GpuKernelMod, int32_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
  AddV2GpuKernelMod, int64_t)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
  AddV2GpuKernelMod, float)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
  AddV2GpuKernelMod, double)
MS_REG_GPU_KERNEL_ONE(
  AddV2,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
  AddV2GpuKernelMod, half)
MS_REG_GPU_KERNEL_ONE(AddV2,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeComplex64)
                        .AddInputAttr(kNumberTypeComplex64)
                        .AddOutputAttr(kNumberTypeComplex64),
                        AddV2GpuKernelMod, Complex<float>)
MS_REG_GPU_KERNEL_ONE(AddV2,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeComplex128)
                        .AddInputAttr(kNumberTypeComplex128)
                        .AddOutputAttr(kNumberTypeComplex128),
                        AddV2GpuKernelMod, Complex<double>)
}  // namespace kernel
}  // namespace mindspore

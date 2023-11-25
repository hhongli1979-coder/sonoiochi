/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/arrays/unstack_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"

namespace mindspore {
namespace kernel {
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeInt8)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt8),
                      UnstackFwdGpuKernelMod, int8_t)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeInt16)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt16),
                      UnstackFwdGpuKernelMod, int16_t)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeInt32)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt32),
                      UnstackFwdGpuKernelMod, int)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeInt64)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeInt64),
                      UnstackFwdGpuKernelMod, int64_t)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeUInt8)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt8),
                      UnstackFwdGpuKernelMod, uint8_t)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeBool)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeBool),
                      UnstackFwdGpuKernelMod, bool)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeUInt16)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt16),
                      UnstackFwdGpuKernelMod, uint16_t)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeUInt32)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt32),
                      UnstackFwdGpuKernelMod, uint32_t)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeUInt64)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeUInt64),
                      UnstackFwdGpuKernelMod, uint64_t)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeFloat16)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat16),
                      UnstackFwdGpuKernelMod, half)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeFloat32)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat32),
                      UnstackFwdGpuKernelMod, float)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeFloat64)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeFloat64),
                      UnstackFwdGpuKernelMod, double)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeComplex64)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeComplex64),
                      UnstackFwdGpuKernelMod, utils::Complex<float>)
MS_REG_GPU_KERNEL_ONE(Unstack,
                      KernelAttr()
                        .AddAllSameAttr(true, 1)
                        .AddInputAttr(kNumberTypeComplex128)
                        .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
                        .AddOutputAttr(kNumberTypeComplex128),
                      UnstackFwdGpuKernelMod, utils::Complex<double>)
}  // namespace kernel
}  // namespace mindspore

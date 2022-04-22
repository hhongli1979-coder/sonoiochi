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

#include "plugin/device/gpu/kernel/nn/fused_masked_softmax_gpu_kernel.h"

namespace mindspore {
namespace kernel {
MS_REG_GPU_KERNEL_TWO(
  FusedMaskedSoftmax,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeFloat32),
  FusedMaskedSoftmaxGpuKernelMod, float, uint8_t)

MS_REG_GPU_KERNEL_TWO(
  FusedMaskedSoftmax,
  KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
  FusedMaskedSoftmaxGpuKernelMod, float, float)

MS_REG_GPU_KERNEL_TWO(
  FusedMaskedSoftmax,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeFloat16),
  FusedMaskedSoftmaxGpuKernelMod, half, uint8_t)

MS_REG_GPU_KERNEL_TWO(
  FusedMaskedSoftmax,
  KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat16),
  FusedMaskedSoftmaxGpuKernelMod, half, float)
}  // namespace kernel
}  // namespace mindspore

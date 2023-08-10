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

#include "plugin/device/gpu/kernel/nn/local_response_norm_gpu_kernel_demo.h"

namespace mindspore {
namespace kernel {
MS_REG_GPU_KERNEL_ONE(LRN,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat32)    // input
                        .AddInputAttr(kNumberTypeInt32)      // depth_radius
                        .AddInputAttr(kNumberTypeFloat32)    // bias
                        .AddInputAttr(kNumberTypeFloat32)    // alpha
                        .AddInputAttr(kNumberTypeFloat32)    // beta
                        .AddInputAttr(kObjectTypeString)     // norm_region
                        .AddOutputAttr(kNumberTypeFloat32),  // output
                      LocalResponseNormGpuKernelMod, float)
MS_REG_GPU_KERNEL_ONE(LRN,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat16)    // input
                        .AddInputAttr(kNumberTypeInt32)      // depth_radius
                        .AddInputAttr(kNumberTypeFloat32)    // bias
                        .AddInputAttr(kNumberTypeFloat32)    // alpha
                        .AddInputAttr(kNumberTypeFloat32)    // beta
                        .AddInputAttr(kObjectTypeString)     // norm_region
                        .AddOutputAttr(kNumberTypeFloat16),  // output
                      LocalResponseNormGpuKernelMod, half)
}  // namespace kernel
}  // namespace mindspore

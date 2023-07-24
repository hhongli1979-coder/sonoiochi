/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/nn/avgpool_gpu_kernel_demo.h"

namespace mindspore {
namespace kernel {
// input, kernel_size, strides, pad_mode, data_format
MS_REG_GPU_KERNEL_ONE(AvgPool,
                      KernelAttr()
                        .AddInputAttr(kNumberTypeFloat32)    // input
                        .AddInputAttr(kNumberTypeInt64)      // kernel_size
                        .AddInputAttr(kNumberTypeInt64)      // strides
                        .AddInputAttr(kNumberTypeInt64)      // pad_mode
                        .AddInputAttr(kNumberTypeInt64)      // data_format
                        .AddOutputAttr(kNumberTypeFloat32),  // out
                      PoolingFwdGpuKernelMod, float)
}  // namespace kernel
}  // namespace mindspore

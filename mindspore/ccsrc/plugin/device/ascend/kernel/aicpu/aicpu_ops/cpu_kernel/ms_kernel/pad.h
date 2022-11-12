/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020. All rights reserved.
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

#ifndef AICPU_KERNELS_NORMALIZED_PAD_D_H
#define AICPU_KERNELS_NORMALIZED_PAD_D_H

#include "cpu_ops_kernel.h"
#include "cpu_kernel_utils.h"
#include <vector>
#include "unsupported/Eigen/CXX11/Tensor"

namespace aicpu {
class PadDCpuKernel : public CpuKernel {
public:
  PadDCpuKernel() = default;
  ~PadDCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

private:
  uint32_t SetMap_pad(CpuKernelContext &ctx);
  uint32_t SetMap_padd(CpuKernelContext &ctx);
  std::map<int, std::function<uint32_t(CpuKernelContext &)>> calls_pad;
  std::map<int, std::function<uint32_t(CpuKernelContext &)>> calls_padd;
};
} // namespace aicpu
#endif
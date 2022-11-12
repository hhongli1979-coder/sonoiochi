/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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

#ifndef AICPU_KERNELS_NORMALIZED_INVGRAD_H_
#define AICPU_KERNELS_NORMALIZED_INVGRAD_H_

#include "cpu_ops_kernel.h"
#include "utils/bcast.h"

namespace aicpu {
class InvGradCpuKernel : public CpuKernel {
 public:
  InvGradCpuKernel() = default;

  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  uint32_t InvGradParamCheck(const CpuKernelContext &ctx) const;

  template <typename T>
  void SpecialCompute(int64_t start, int64_t end,
                      const T *input1, const T *input2, T *output) const;

  template <typename T>
  uint32_t NoBcastCompute(const CpuKernelContext &ctx) const;

  template <typename T>
  uint32_t InvGradCompute(const CpuKernelContext &ctx) const;
};
}  // namespace aicpu
#endif

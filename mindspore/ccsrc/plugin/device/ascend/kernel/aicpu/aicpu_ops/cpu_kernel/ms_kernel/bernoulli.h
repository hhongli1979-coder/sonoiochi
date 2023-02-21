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
#ifndef AICPU_KERNELS_NORMALIZED_BERNOULLI_H
#define AICPU_KERNELS_NORMALIZED_BERNOULLI_H

#include "cpu_ops_kernel.h"

namespace aicpu {
class BernoulliCpuKernel : public CpuKernel {
 public:
  BernoulliCpuKernel() = default;
  ~BernoulliCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T, typename S>
  uint32_t BernoulliCompute(CpuKernelContext &ctx);

  template <typename T, typename S>
  uint32_t ParaCompute(const CpuKernelContext &ctx, int64_t input_elements_nums, S *randomData, T *output_data);

  template <typename T, typename S>
  void DoCompute(const CpuKernelContext &ctx, int64_t start, int64_t end, S *randomData, T *output_data);
};
}  // namespace aicpu
#endif  // AICPU_KERNELS_NORMALIZED_BERNOULLI_H_

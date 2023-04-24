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
#ifndef AICPU_KERNELS_NORMALIZED_PT_KERNELS_MULTINOMIALWITHREPLACEMENT_H
#define AICPU_KERNELS_NORMALIZED_PT_KERNELS_MULTINOMIALWITHREPLACEMENT_H

#include "cpu_ops_kernel.h"

namespace aicpu {
class MultinomialWithReplacementCpuKernel : public CpuKernel {
 public:
  MultinomialWithReplacementCpuKernel() = default;
  ~MultinomialWithReplacementCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T>
  void MultinomialWithReplacementCompute(const CpuKernelContext &ctx, int64_t start, int64_t end, T *randomData,
                                         bool &is_failed);

  template <typename T>
  uint32_t DoCompute(const CpuKernelContext &ctx, Tensor *input, Tensor *output);

  template <typename T>
  uint32_t ParaCompute(const CpuKernelContext &ctx, T *randomData);

  template <typename T>
  uint32_t TrueCompute(const CpuKernelContext &ctx, int64_t numsamples, int i, T *randomData, int64_t *cur_out);

  template <typename T>
  uint32_t FalseCompute(const CpuKernelContext &ctx, int64_t numsamples, int i, T *randomData, int64_t *cur_out);

  int64_t batch_size;
  int64_t num_classes;
  int64_t seed;
  int64_t offset;
};
}  // namespace aicpu
#endif  // AICPU_KERNELS_NORMALIZED_PT_KERNELS_MULTINOMIALWITHREPLACEMENT_H

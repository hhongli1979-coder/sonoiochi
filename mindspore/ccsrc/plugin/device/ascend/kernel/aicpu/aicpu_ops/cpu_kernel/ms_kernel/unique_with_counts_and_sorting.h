/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.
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

#ifndef AICPU_KERNELS_NORMALIZED_UNIQUE_WITH_COUNTS_AND_SORTING_H_
#define AICPU_KERNELS_NORMALIZED_UNIQUE_WITH_COUNTS_AND_SORTING_H_

#include "algorithm"
#include "cpu_ops_kernel.h"

namespace aicpu {
class UniqueWithCountsAndSortingCpuKernel : public CpuKernel {
 public:
  UniqueWithCountsAndSortingCpuKernel() = default;
  ~UniqueWithCountsAndSortingCpuKernel() override = default;

 protected:
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T>
  uint32_t DoCompute(CpuKernelContext &ctx);

  uint32_t ExtraParamCheck(CpuKernelContext &ctx);

  DataType input_type_ = DT_INT32;
  bool return_inverse_ = false;
  bool return_counts_ = false;
  bool sorted_ = true;
};
}  // namespace aicpu
#endif

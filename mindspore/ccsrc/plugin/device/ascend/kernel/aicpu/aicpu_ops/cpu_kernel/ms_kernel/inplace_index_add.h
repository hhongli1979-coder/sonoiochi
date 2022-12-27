/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.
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

#ifndef AICPU_KERNELS_NORMALIZED_INPLACE_INDEX_ADD_H_
#define AICPU_KERNELS_NORMALIZED_INPLACE_INDEX_ADD_H_

#include "algorithm"
#include "cpu_ops_kernel.h"
#include "map"
#include "vector"

namespace aicpu {
class InplaceIndexAddCpuKernel : public CpuKernel {
 public:
  InplaceIndexAddCpuKernel() = default;
  ~InplaceIndexAddCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  uint32_t InplaceIndexAddParamCheck(CpuKernelContext &ctx);
  template <typename T>
  uint32_t InplaceIndexAddCompute(CpuKernelContext &ctx);
  template <typename T>
  uint32_t SpecialCompute(CpuKernelContext &ctx, std::vector<int32_t> ind,
                          int64_t start, int64_t end);
  uint32_t DoCompute(std::vector<int32_t> &pos, std::vector<int64_t> &strides,
                     int64_t k, int32_t in);
  uint32_t Select(Tensor *tensor, int32_t dim, int32_t index,
                  std::vector<int32_t> &pos);
  uint32_t Stride(Tensor *tensor, std::vector<int64_t> &strides);
  uint32_t Index(CpuKernelContext &ctx, std::vector<int32_t> &x1,
                 std::vector<int32_t> &x2);
};
}  // namespace aicpu
#endif  // AICPU_KERNELS_NORMALIZED_INPLACE_INDEX_ADD_H_
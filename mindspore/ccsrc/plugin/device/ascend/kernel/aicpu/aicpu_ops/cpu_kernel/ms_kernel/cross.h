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
#ifndef AICPU_KERNELS_NORMALIZED_CROSS_H_
#define AICPU_KERNELS_NORMALIZED_CROSS_H_
#include "cpu_ops_kernel.h"
#include "status.h"

namespace aicpu {
class CrossCpuKernel : public CpuKernel {
 public:
  CrossCpuKernel() = default;
  ~CrossCpuKernel() override = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T1>
  uint32_t CrossCompute(const CpuKernelContext &ctx);

  KernelStatus GetDimAndCheck(const CpuKernelContext &ctx);

  std::vector<int64_t> StridesCompute(int64_t stride_length,
                                      std::vector<int64_t> data_dims);

  void InitStride(const CpuKernelContext &ctx);
  template <typename T1>
  void SetResult(const CpuKernelContext &ctx, int64_t input1_data_start,
                 int64_t input2_data_start, int64_t output_data_start);

  template <typename T1>
  void ParallelCompute(const CpuKernelContext &ctx, int64_t start, int64_t end);
  int32_t dim_ = 0;
  std::vector<int64_t> a_stride_;
  std::vector<int64_t> b_stride_;
  std::vector<int64_t> r_stride_;
  
  int64_t input1_data_stride_ = 0;
  int64_t input2_data_stride_ = 0;
  int64_t output_data_stride_ = 0;
};
}  // namespace aicpu
#endif
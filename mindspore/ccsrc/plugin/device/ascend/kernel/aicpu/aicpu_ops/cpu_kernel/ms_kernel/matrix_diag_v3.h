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
#ifndef AICPU_KERNELS_NORMALIZED_MATRIX_DIAG_V3_H_
#define AICPU_KERNELS_NORMALIZED_MATRIX_DIAG_V3_H_

#include "cpu_ops_kernel.h"
#include "status.h"

namespace aicpu {
class MatrixDiagV3CpuKernel : public CpuKernel {
public:
  ~MatrixDiagV3CpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

private:
  KernelStatus CheckParam(const CpuKernelContext &ctx);
  std::pair<int, int> ComputeDiagLenAndContentOffset(
      int diag_index) const;
  template <typename T>
  KernelStatus DoCompute(const CpuKernelContext &ctx);
  KernelStatus AdjustRowsAndCols();
  KernelStatus GetDiagIndex(const CpuKernelContext &ctx);
  template <typename T>
  void SetResult(const CpuKernelContext &ctx, const T padding_value,
                 int64_t diag_batch_base_index);
  
  bool left_align_superdiagonal_ = true;
  bool left_align_subdiagonal_ = true;
  int32_t num_rows_ = -1;
  int32_t num_cols_ = -1;
  int64_t max_diag_len_ = 0;
  int32_t min_num_rows_ = 0;
  int32_t min_num_cols_ = 0;
  int32_t lower_diag_index_ = 0;
  int32_t upper_diag_index_ = 0;
  int64_t elem_ = 0;
};
} // namespace aicpu
#endif

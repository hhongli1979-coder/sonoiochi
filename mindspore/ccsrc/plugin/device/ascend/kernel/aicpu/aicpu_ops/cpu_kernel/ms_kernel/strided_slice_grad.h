/**
 * Copyright (c) 2022-2022 Huawei Technologies Co., Ltd.  All rights reserved.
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

#ifndef AICPU_KERNELS_NORMALIZED_STRIDED_SLICE_GRAD_H_
#define AICPU_KERNELS_NORMALIZED_STRIDED_SLICE_GRAD_H_
#include <vector>

#include "cpu_ops_kernel.h"
#include "kernel_log.h"
#include "status.h"

namespace aicpu {
class StridedSliceGradCpuKernel : public CpuKernel {
 public:
  StridedSliceGradCpuKernel() = default;
  ~StridedSliceGradCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  uint32_t ParseIndexGradInput(const CpuKernelContext &ctx, uint32_t index, std::vector<int64_t> &vec);
  bool CheckValueSupported(DataType input_shape_type, DataType input_begin_type, DataType input_end_type,
                           DataType input_strides_type);

  template <typename T>
  bool StridedSliceGrad(CpuKernelContext &ctx);
  template <typename T, typename S>
  bool CalStridedSliceGrad(CpuKernelContext &ctx);
  uint32_t GetGradMaskAttr(const CpuKernelContext &ctx, const std::string attr, int64_t &mask) const;
  uint32_t ParseKernelGradParams(const CpuKernelContext &ctx);

 private:
  std::vector<int64_t> begin_;
  std::vector<int64_t> end_;
  std::vector<int64_t> strides_;
  std::vector<int64_t> x_shape_;
  std::vector<int64_t> output_shape_value_;
  int64_t begin_mask_ = 0;
  int64_t end_mask_ = 0;
  int64_t ellipsis_mask_ = 0;
  int64_t new_axis_mask_ = 0;
  int64_t shrink_axis_mask_ = 0;
  int64_t shape_dim_output;
  int64_t slice_len;
};
}  // namespace aicpu
#endif
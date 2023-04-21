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

#ifndef AICPU_KERNELS_NORMALIZED_RESIZE_H
#define AICPU_KERNELS_NORMALIZED_RESIZE_H

#include <string>

#include "Eigen/Core"
#include "cpu_ops_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "kernel_log.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace aicpu {
class ResizeCpuKernel : public CpuKernel {
 public:
  ResizeCpuKernel() = default;
  ~ResizeCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  uint32_t GetInputAndCheckValid(CpuKernelContext &ctx);

  uint32_t GetAttrAndCheckValid(CpuKernelContext &ctx);

  uint32_t DoInit(CpuKernelContext &ctx);

  uint32_t CheckAndInit(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoComputeByNearest(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoComputeByLinear(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoComputeByBiCubic(CpuKernelContext &ctx);

  template <typename T>
  uint32_t BiCubicInnerCompute(CpuKernelContext &ctx);

  std::string mode;

  std::vector<int64_t> x_dim_sizes_;
  std::vector<int64_t> y_dim_sizes_;

  size_t batch_size_;
  size_t channel_;
  size_t bc_;
  size_t in_height_;
  size_t in_width_;
  size_t out_height_;
  size_t out_width_;

  int64_t input_num_;
  int64_t output_num_;
  size_t out_hw_size_;
  size_t in_hw_size_;
  size_t bhwc_size_;

  bool align_corners_ = false;
  float cubic_coeff_a_ = -0.75;
  float height_scale_ = 0;
  float width_scale_ = 0;

  float scales_h_ = 0;
  float scales_w_ = 0;
};
}  // namespace aicpu
#endif  // #ifndef AICPU_KERNELS_NORMALIZED_RESIZE_H
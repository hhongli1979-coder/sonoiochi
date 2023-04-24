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

#ifndef AICPU_KERNELS_NORMALIZED_PT_KERNELS_RESIZE_GRAD_H
#define AICPU_KERNELS_NORMALIZED_PT_KERNELS_RESIZE_GRAD_H

#include "cpu_ops_kernel.h"

namespace aicpu {
class ResizeGradCpuKernel : public CpuKernel {
 public:
  ResizeGradCpuKernel() = default;
  ~ResizeGradCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T>
  uint32_t GetInputAndCheck(CpuKernelContext &ctx);

  uint32_t GetAttrAndCheck(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoCompute(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoLinearCompute(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoNearestCompute(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoBicubicCompute(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoBicubicSameSizeCompute(CpuKernelContext &ctx);

  template <typename T>
  uint32_t DoBicubicGeneralCompute(CpuKernelContext &ctx);

  std::vector<int64_t> original_size_;
  std::vector<int64_t> grads_shape_;
  std::string mode_ = "nearest";
  std::string nearest_mode_ = "round_prefer_floor";
  bool align_corners_ = false;
  int64_t batch_size_;
  int64_t channel_;
  int64_t channels_;
  int64_t in_height_;
  int64_t in_width_;
  int64_t out_height_;
  int64_t out_width_;
  int64_t out_hw_size_;
  int64_t in_hw_size_;
  size_t ndim_;
  size_t odim_;
  double scale_h_ = 0.;
  double scale_w_ = 0.;
  float cubic_coeff_a_ = -0.75;
};
}  // namespace aicpu
#endif  // #ifndef AICPU_KERNELS_NORMALIZED_PT_KERNELS_RESIZE_GRAD_H
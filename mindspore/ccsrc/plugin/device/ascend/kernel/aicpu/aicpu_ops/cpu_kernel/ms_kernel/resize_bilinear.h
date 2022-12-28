/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2021. All rights reserved.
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
#ifndef AICPU_KERNELS_NORMALIZED_RESIZE_BILINEAR_H
#define AICPU_KERNELS_NORMALIZED_RESIZE_BILINEAR_H

#include <string>
#include "Eigen/Core"
#include "cpu_ops_kernel.h"

namespace aicpu {
struct CachedInterpolation {
  int64_t lower;  // Lower source index used in the interpolation
  int64_t upper;  // Upper source index used in the interpolation
  float lerp;
};

float Scaling(size_t in_size, size_t out_size, bool align_corners);

template <typename T>
inline T ComputeLerp(T top_left, T top_right, T bottom_left, T bottom_right,
                     T x_lerp, T y_lerp);

float ScaleGrid(const int x, const float scale);

void ComputeInterpolationWeights(const size_t out_size, const size_t in_size,
                                 const float scale,
                                 CachedInterpolation *interpolation);

class ResizeBilinearCpuKernel : public CpuKernel {
 public:
  ~ResizeBilinearCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  uint32_t GetInputAndCheck(CpuKernelContext &ctx);

  template <typename T1, typename T2>
  uint32_t DoCompute(const CpuKernelContext &ctx);

  std::vector<int64_t> size_;
  std::vector<int64_t> shape_;
  DataType dtype_ = DT_INT32;
  bool align_corners_ = false;
  float height_scale_ = 0;
  float width_scale_ = 0;
};
}  // namespace aicpu
#endif

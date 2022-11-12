/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifndef AICPU_KERNELS_NORMALIZED_GRIDSAMPLER3D_H_
#define AICPU_KERNELS_NORMALIZED_GRIDSAMPLER3D_H_

#include "Eigen/Core"
#include "cpu_ops_kernel.h"

namespace aicpu {
class GridSampler3DCpuKernel : public CpuKernel {
 public:
  GridSampler3DCpuKernel() = default;
  ~GridSampler3DCpuKernel() override = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T>
  uint32_t GridSampler3DCompute(CpuKernelContext &ctx);

  uint32_t GridSampler3DComputeHalf(const CpuKernelContext &ctx);

  bool check_attr(const CpuKernelContext &ctx);

  std::vector<int64_t> stride_comput(const std::vector<int64_t> &shape);

  bool NextIndex(const std::vector<int64_t> &shape,
                        std::vector<int64_t> &iter) const;

  template <typename T>
  void bilinear_compute(std::vector<T *> addr, std::vector<T> location,
                        const int64_t y_c,
                        int64_t x_ptr_NC,
                        int64_t y_ptr_NCDHW);

  void bilinear_compute_half(
      std::vector<Eigen::half *> addr, std::vector<float> location,
      const int64_t y_c, int64_t x_ptr_NC,
      int64_t y_ptr_NCDHW);

  template <typename T>
  void nearest_compute(std::vector<T *> addr, std::vector<T> location,
                       const int64_t y_c,
                       int64_t x_ptr_NC,
                       int64_t y_ptr_NCDHW);

  void nearest_compute_half(
      std::vector<Eigen::half *> addr, std::vector<float> location,
      const int64_t y_c, int64_t x_ptr_NC,
      int64_t y_ptr_NCDHW);

  template <typename T>
  T grid_sampler_compute_source_index(T coord, int64_t size);

  template <typename T>
  T reflect_coordinates(T coord, int64_t twice_low, int64_t twice_high);

  bool within_bounds_3d(int64_t d, int64_t h, int64_t w,
                        const std::vector<int64_t> &shape) const;

  uint32_t InitConst(const CpuKernelContext &ctx);

  template <typename T>
  void SetResult(const CpuKernelContext &ctx, size_t start, size_t end);

  void SetResultHalf(const CpuKernelContext &ctx, size_t start, size_t end);

  std::vector<int64_t> x_dims;
  std::vector<int64_t> y_dims;
  std::vector<int64_t> grid_dims;

  std::vector<int64_t> x_stride;
  std::vector<int64_t> grid_stride;
  std::vector<int64_t> y_stride;

  std::string interpolation_mode;
  std::string padding_mode;
  bool align_corners;
};
}  // namespace aicpu
#endif

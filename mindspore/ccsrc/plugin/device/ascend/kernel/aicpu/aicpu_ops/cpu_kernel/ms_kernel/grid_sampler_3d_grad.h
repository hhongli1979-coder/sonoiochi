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
#ifndef AICPU_KERNELS_NORMALIZED_GRIDSAMPLER3DGRAD_H_
#define AICPU_KERNELS_NORMALIZED_GRIDSAMPLER3DGRAD_H_

#include "Eigen/Core"
#include "cpu_ops_kernel.h"

namespace aicpu {
class GridSampler3DGradCpuKernel : public CpuKernel {
 public:
  GridSampler3DGradCpuKernel() = default;
  ~GridSampler3DGradCpuKernel() override = default;

  uint32_t Compute(CpuKernelContext &ctx) override;

 private:
  template <typename T>
  uint32_t GridSampler3DGradCompute(CpuKernelContext &ctx);

  uint32_t GridSampler3DGradComputeHalf(CpuKernelContext &ctx);

  bool check_attr(const CpuKernelContext &ctx);

  std::vector<int64_t> stride_comput(const std::vector<int64_t> &shape);

  template <typename T>
  void bilinear_compute(const std::vector<T *> &addr,
                        const std::vector<T> &location,
                        const std::vector<int64_t> &NDHW,
                        const int64_t &dgrid_ptr_NDHW, const int64_t &x_ptr_N);

  void bilinear_compute_half(const std::vector<Eigen::half *> &addr,
                             const std::vector<float> &location,
                             const std::vector<int64_t> &NDHW,
                             const int64_t &dgrid_ptr_NDHW,
                             const int64_t &x_ptr_N);

  template <typename T>
  void nearest_compute(const std::vector<T *> &addr,
                       const std::vector<T> &location,
                       const std::vector<int64_t> &NDHW,
                       const int64_t &dgrid_ptr_NDHW);

  void nearest_compute_half(const std::vector<Eigen::half *> &addr,
                            const std::vector<float> &location,
                            const std::vector<int64_t> &NDHW,
                            const int64_t &dgrid_ptr_NDHW);

  template <typename T>
  T grid_sampler_compute_source_index_set_grad(T coord, int64_t size,
                                               const std::string padding_mode,
                                               bool align_corners, T *grad_x);

  template <typename T>
  T clip_coordinates_set_grad(T x, int64_t clip_limit, T *grad_x);

  template <typename T>
  T reflect_coordinates_set_grad(T x, int64_t twice_low, int64_t twice_high,
                                 T *grad_x);

  template <typename T>
  void safe_add_3d(T *data, const std::vector<int64_t> &loc,
                   const std::vector<int64_t> &stride,
                   const std::vector<int64_t> &shape, const T delta);

  bool within_bounds_3d(const std::vector<int64_t> &loc,
                        const std::vector<int64_t> &shape);

  void SetResultHalf(CpuKernelContext &ctx, int64_t start, int64_t end);

  template <typename T>
  void SetResult(const CpuKernelContext &ctx, int64_t start, int64_t end);

  uint32_t InitConst(const CpuKernelContext &ctx);
  std::vector<int64_t> grad_dims;
  std::vector<int64_t> x_dims;
  std::vector<int64_t> grid_dims;
  std::vector<int64_t> dx_dims;
  std::vector<int64_t> dgrid_dims;

  std::vector<int64_t> x_stride;
  std::vector<int64_t> grad_stride;
  std::vector<int64_t> dx_stride;
  std::vector<int64_t> dgrid_stride;

  std::string interpolation_mode;
  std::string padding_mode;
  bool align_corners;
};
}  // namespace aicpu
#endif

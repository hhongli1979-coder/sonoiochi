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
#include "schur.h"
#include "Eigen/Dense"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 2;
const uint32_t kInputNum = 1;
const char *kSchur = "Schur";
constexpr int64_t kParallelDataNums = 16 * 1024;
constexpr int64_t kParallelDataNumsMid = 128 * 1024;

#define SCHUR_COMPUTE(DTYPE, TYPE, CTX)                 \
  case (DTYPE): {                                       \
    uint32_t result = SchurCompute<TYPE>(CTX);          \
    if (result != KERNEL_STATUS_OK) {                   \
      KERNEL_LOG_ERROR("Schur kernel compute failed."); \
      return result;                                    \
    }                                                   \
    break;                                              \
  }

#define SCHUR_COMPUTE_COMPLEX(DTYPE, TYPE, CTX)         \
  case (DTYPE): {                                       \
    uint32_t result = SchurComputeComplex<TYPE>(CTX);   \
    if (result != KERNEL_STATUS_OK) {                   \
      KERNEL_LOG_ERROR("Schur kernel compute failed."); \
      return result;                                    \
    }                                                   \
    break;                                              \
  }
}  // namespace

namespace aicpu {
uint32_t SchurCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "[%s] check input and output failed.", kSchur);
  KERNEL_HANDLE_ERROR(SchurCheck(ctx), "[%s] check params failed.", kSchur);
  auto data_type = ctx.Input(0)->GetDataType();
  switch (data_type) {
    SCHUR_COMPUTE(DT_FLOAT, float, ctx)
    SCHUR_COMPUTE(DT_DOUBLE, double, ctx)
    SCHUR_COMPUTE_COMPLEX(DT_COMPLEX64, std::complex<float>, ctx)
    SCHUR_COMPUTE_COMPLEX(DT_COMPLEX128, std::complex<double>, ctx)
    default:
      KERNEL_LOG_ERROR("Schur kernel data type [%s] not support.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

uint32_t SchurCpuKernel::SchurCheck(CpuKernelContext &ctx) {
  KERNEL_CHECK_NULLPTR(ctx.Input(0)->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input data failed.")
  KERNEL_CHECK_NULLPTR(ctx.Output(0)->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get output 0 data failed")
  KERNEL_CHECK_NULLPTR(ctx.Output(1)->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get output 1 data failed")
  KERNEL_CHECK_NULLPTR(ctx.Input(0)->GetTensorShape(), KERNEL_STATUS_PARAM_INVALID, "Get input tensor shape failed.")
  std::vector<int64_t> shape_x = ctx.Input(0)->GetTensorShape()->GetDimSizes();
  size_t shape_size = shape_x.size();
  KERNEL_CHECK_FALSE((shape_size > 1), KERNEL_STATUS_PARAM_INVALID, "Input x must be at least rank 2.")
  KERNEL_CHECK_FALSE((shape_x[shape_size - 2] > 0), KERNEL_STATUS_PARAM_INVALID,
                     "Dimension [%zu] must be at least 1, but [%zu].", shape_size - 2, shape_x[shape_size - 2])
  KERNEL_CHECK_FALSE((shape_x[shape_size - 1] > 0), KERNEL_STATUS_PARAM_INVALID,
                     "Dimension [%zu] must be at least 1, but [%zu].", shape_size - 1, shape_x[shape_size - 1])

  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SchurCpuKernel::SchurCompute(CpuKernelContext &ctx) {
  auto input_a = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  auto output_t = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  auto output_u = reinterpret_cast<T *>(ctx.Output(1)->GetData());

  std::vector<int64_t> shape_x = ctx.Input(0)->GetTensorShape()->GetDimSizes();
  size_t shape_size = shape_x.size();
  int64_t m = shape_x[shape_size - 2];
  int64_t size_mm = m * m;
  typedef Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MatrixX;
  if (size_mm > 0) {
    size_t martix_num = ctx.Input(0)->NumElements() / size_mm;
    int64_t data_size = ctx.Input(0)->NumElements() * sizeof(T);
    if (data_size <= kParallelDataNums) {
      for (size_t i = 0; i < martix_num; i++) {
        Eigen::Map<MatrixX> matrix_a(input_a + i * size_mm, m, m);
        Eigen::RealSchur<MatrixX> schur(matrix_a, true);
        Eigen::Map<MatrixX> matrix_t(output_t + i * size_mm, m, m);
        Eigen::Map<MatrixX> matrix_u(output_u + i * size_mm, m, m);
        matrix_t = schur.matrixT();
        matrix_u = schur.matrixU();
      }
    } else {
      uint32_t min_core_num = 1;
      uint32_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2);
      if (data_size <= kParallelDataNumsMid) {
        max_core_num = std::min(max_core_num, 4U);  // up to 4 cpu cores
      }
      if (max_core_num > martix_num) {
        max_core_num = martix_num;
      }
      auto shard_schur = [&](size_t start, size_t end) {
        for (size_t i = start; i < end; i++) {
          Eigen::Map<MatrixX> matrix_a(input_a + i * size_mm, m, m);
          Eigen::RealSchur<MatrixX> schur(matrix_a, true);
          Eigen::Map<MatrixX> matrix_t(output_t + i * size_mm, m, m);
          Eigen::Map<MatrixX> matrix_u(output_u + i * size_mm, m, m);
          matrix_t = schur.matrixT();
          matrix_u = schur.matrixU();
        }
      };
      KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, martix_num, martix_num / max_core_num, shard_schur),
                          "Schur Compute failed.");
    }
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SchurCpuKernel::SchurComputeComplex(CpuKernelContext &ctx) {
  auto input_a = reinterpret_cast<T *>(ctx.Input(0)->GetData());
  auto output_t = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  auto output_u = reinterpret_cast<T *>(ctx.Output(1)->GetData());

  std::vector<int64_t> shape_x = ctx.Input(0)->GetTensorShape()->GetDimSizes();
  size_t shape_size = shape_x.size();
  int64_t m = shape_x[shape_size - 2];
  int64_t size_mm = m * m;
  typedef Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MatrixX;
  if (size_mm > 0) {
    size_t martix_num = ctx.Input(0)->NumElements() / size_mm;
    int64_t data_size = ctx.Input(0)->NumElements() * sizeof(T);
    if (data_size <= kParallelDataNums) {
      for (size_t i = 0; i < martix_num; i++) {
        Eigen::Map<MatrixX> matrix_a(input_a + i * size_mm, m, m);
        Eigen::ComplexSchur<MatrixX> schur(matrix_a, true);
        Eigen::Map<MatrixX> matrix_t(output_t + i * size_mm, m, m);
        Eigen::Map<MatrixX> matrix_u(output_u + i * size_mm, m, m);
        matrix_t = schur.matrixT();
        matrix_u = schur.matrixU();
      }
    } else {
      uint32_t min_core_num = 1;
      uint32_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2);
      if (data_size <= kParallelDataNumsMid) {
        max_core_num = std::min(max_core_num, 4U);  // up to 4 cpu cores
      }
      if (max_core_num > martix_num) {
        max_core_num = martix_num;
      }
      auto shard_schur = [&](size_t start, size_t end) {
        for (size_t i = start; i < end; i++) {
          Eigen::Map<MatrixX> matrix_a(input_a + i * size_mm, m, m);
          Eigen::ComplexSchur<MatrixX> schur(matrix_a, true);
          Eigen::Map<MatrixX> matrix_t(output_t + i * size_mm, m, m);
          Eigen::Map<MatrixX> matrix_u(output_u + i * size_mm, m, m);
          matrix_t = schur.matrixT();
          matrix_u = schur.matrixU();
        }
      };
      KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, martix_num, martix_num / max_core_num, shard_schur),
                          "Schur Compute failed.");
    }
  }
  return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(kSchur, SchurCpuKernel);
}  // namespace aicpu
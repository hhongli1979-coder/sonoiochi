/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/kernel/aicpu/aicpu_ops/matrix_determinant_kernels.h"
#include <string>
#include <thread>
#include <complex>
#include <Eigen/Dense>
#include "proto/aicpu_tensor.pb.h"
#include "common/atomic_op.h"
#include "utils/eigen_tensor.h"
#include "aicpu_sharder/aicpu_sharder.h"

namespace aicpu {
namespace {
constexpr auto kMatrixDeterminantInputNum = 1;
constexpr auto kMatrixDeterminantOutputNum = 1;
constexpr auto kDim0 = 0;
constexpr auto kDim1 = 1;

std::vector<int64_t> GetShape(const ::aicpuops::TensorShape &shape) {
  std::vector<int64_t> res;
  for (int i = 0; i < shape.dim_size(); ++i) {
    res.push_back(shape.dim(i).size());
  }
  return res;
}
}  // namespace

uint32_t MatrixDeterminantKernel::ParseKernelParam() {
  if (node_def_.inputs_size() != kMatrixDeterminantInputNum) {
    AICPU_LOGE("For 'MatrixDeterminant', input number must be 1, but got %d", node_def_.inputs_size());
    return kAicpuKernelStateInvalid;
  }

  if (node_def_.outputs_size() != kMatrixDeterminantOutputNum) {
    AICPU_LOGE("For 'MatrixDeterminant', output number must be 1, but got %d", node_def_.outputs_size());
    return kAicpuKernelStateInvalid;
  }

  aicpuops::Tensor input_tensor = node_def_.inputs(0);
  input_data_type_ = static_cast<aicpuops::DataType>(input_tensor.tensor_type());
  input_shape_ = GetShape(input_tensor.tensor_shape());
  return kAicpuKernelStateSucess;
}

template <typename T>
uint32_t MatrixDeterminantKernel::MatrixDeterminantTask() {
  const auto input_addr = reinterpret_cast<T *>(io_addrs_[kDim0]);
  auto output_addr = reinterpret_cast<T *>(io_addrs_[kDim1]);
  auto m = input_shape_.back();
  const int elem_num = std::accumulate(input_shape_.begin(), input_shape_.end(), 1, std::multiplies<int64_t>());

  auto shard_matrix_determinant = [&](size_t start, size_t end) {
    for (size_t k = start; k < end; k++) {
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> eMatrix(m, m);
      for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
          eMatrix(i, j) = *(input_addr + k * m * m + i * m + j);
        }
      }
      T result = eMatrix.determinant();
      *(output_addr + k) = result;
    }
  };
  const int64_t per_unit_size =
    static_cast<int64_t>(elem_num) / static_cast<int64_t>(std::thread::hardware_concurrency());
  ParallelFor(static_cast<int64_t>(elem_num), per_unit_size, shard_matrix_determinant);

  return kAicpuKernelStateSucess;
}

uint32_t MatrixDeterminantKernel::DoCompute() {
  switch (input_data_type_) {
    case aicpuops::DataType::MS_FLOAT32:
      return MatrixDeterminantTask<float>();
    case aicpuops::DataType::MS_FLOAT64:
      return MatrixDeterminantTask<double>();
    case aicpuops::DataType::MS_COMPLEX64:
      return MatrixDeterminantTask<std::complex<std::float_t>>();
    case aicpuops::DataType::MS_COMPLEX128:
      return MatrixDeterminantTask<std::complex<std::double_t>>();
    default:
      AICPU_LOGE("MatrixDeterminant kernel data type [%s] not support.", static_cast<int>(input_data_type_));
      return kAicpuKernelStateInvalid;
  }
}
}  // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t MatrixDeterminant(void *param) {
  aicpu::MatrixDeterminantKernel matrix_determinant_kernel;
  return matrix_determinant_kernel.Compute(param);
}
}

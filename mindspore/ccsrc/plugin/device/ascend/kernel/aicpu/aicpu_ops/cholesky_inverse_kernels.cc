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
#include "plugin/device/ascend/kernel/aicpu/aicpu_ops/cholesky_inverse_kernels.h"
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
constexpr auto kCholeskyInverseInputNum = 1;
constexpr auto kCholeskyInverseOutputNum = 1;
constexpr auto kDim0 = 0;
constexpr auto kDim1 = 1;
constexpr auto kCholeskyInverseInputDim = 2;

std::vector<int64_t> GetShape(const ::aicpuops::TensorShape &shape) {
  std::vector<int64_t> res;
  for (int i = 0; i < shape.dim_size(); ++i) {
    res.push_back(shape.dim(i).size());
  }
  return res;
}
}  // namespace

uint32_t CholeskyInverseKernel::ParseKernelParam() {
  if (node_def_.inputs_size() != kCholeskyInverseInputNum) {
    AICPU_LOGE("For 'CholeskyInverse', input number must be 1, but got %d", node_def_.inputs_size());
    return kAicpuKernelStateInvalid;
  }

  if (node_def_.outputs_size() != kCholeskyInverseOutputNum) {
    AICPU_LOGE("For 'CholeskyInverse', output number must be 1, but got %d", node_def_.outputs_size());
    return kAicpuKernelStateInvalid;
  }

  aicpuops::Tensor input_tensor = node_def_.inputs(0);
  input_data_type_ = static_cast<aicpuops::DataType>(input_tensor.tensor_type());
  input_shape_ = GetShape(input_tensor.tensor_shape());
  auto input_dims = input_shape_.size();
  if (input_dims != kCholeskyInverseInputDim) {
    KERNEL_LOG_ERROR("CholeskyInverse input dim must be %d!", kCholeskyInverseInputDim);
    return kAicpuKernelStateInvalid;
  } else if (input_shape_[input_dims - 2] != input_shape_[input_dims - 1]) {
    KERNEL_LOG_ERROR("CholeskyInverse input must be a square matrix!");
    return kAicpuKernelStateInvalid;
  }

  output_data_size_ = GetTensorMemSizeByShape(node_def_.outputs(kDim0));

  ::google::protobuf::Map<::std::string, ::aicpuops::AttrValue> attrs = node_def_.attrs();
  upper_ = attrs["upper"].b();

  return kAicpuKernelStateSucess;
}

template <typename T>
uint32_t CholeskyInverseKernel::CholeskyInverseTask() {
  const auto input_addr = reinterpret_cast<T *>(io_addrs_[kDim0]);
  auto output_addr = reinterpret_cast<T *>(io_addrs_[kDim1]);
  auto cp_ret = memset_s(reinterpret_cast<void *>(output_addr), output_data_size_, 0x0, output_data_size_);
  if (cp_ret != EOK) {
    AICPU_LOGE("For 'CholeskyInverse',  memset for output error, errorno: %d, size: %d.", cp_ret, output_data_size_);
    return kAicpuKernelStateInvalid;
  }

  typedef Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MatrixXd;
  auto n = input_shape_[0];
  Eigen::Map<MatrixXd> A(input_addr, n, n);
  MatrixXd result;
  if (upper_) {
    result = (A.transpose() * A).inverse();
  } else {
    result = (A * A.transpose()).inverse();
  }
  for (int64_t i = 0; i < n; i++) {
    for (int64_t j = 0; j < n; j++) {
      *(output_addr + i * n + j) = result(i, j);
    }
  }

  return kAicpuKernelStateSucess;
}

uint32_t CholeskyInverseKernel::DoCompute() {
  switch (input_data_type_) {
    case aicpuops::DataType::MS_FLOAT32:
      return CholeskyInverseTask<float>();
    case aicpuops::DataType::MS_FLOAT64:
      return CholeskyInverseTask<double>();
    default:
      AICPU_LOGE("CholeskyInverse kernel data type [%s] not support.", static_cast<int>(input_data_type_));
      return kAicpuKernelStateInvalid;
  }
}
}  // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t CholeskyInverse(void *param) {
  aicpu::CholeskyInverseKernel cholesky_inverse_kernel;
  return cholesky_inverse_kernel.Compute(param);
}
}

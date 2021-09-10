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

#include "backend/kernel_compiler/cpu/log_matrix_determinant_cpu_kernel.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "Eigen/LU"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputSize = 1;
constexpr size_t kOutputSize = 2;
constexpr int64_t kParallelDataNums = 8 * 1024;
}  // namespace

void LogMatrixDeterminantCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  if (input_num != kInputSize) {
    MS_LOG(EXCEPTION) << "Input number is " << input_num << ", but LogMatrixDeterminant needs 1 output.";
  }
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  if (output_num != kOutputSize) {
    MS_LOG(EXCEPTION) << "Output number is " << output_num << ", but LogMatrixDeterminant needs 2 output.";
  }
  auto shape_x = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto shape_sign = AnfAlgo::GetOutputInferShape(kernel_node, 0);
  auto shape_y = AnfAlgo::GetOutputInferShape(kernel_node, 1);
  size_t shape_size_x = shape_x.size();
  size_t shape_size_sign = shape_sign.size();
  size_t shape_size_y = shape_y.size();
  if (shape_size_x < 2) {
    MS_LOG(EXCEPTION) << "Input x must be at least rank 2.";
  }
  if (shape_x[shape_size_x - 1] < 1) {
    MS_LOG(EXCEPTION) << "Input x last dimension must be at least 1.";
  }
  if (shape_x[shape_size_x - 2] != shape_x[shape_size_x - 1]) {
    MS_LOG(EXCEPTION) << "Input x dimensions must be equal.";
  }
  if (shape_size_x == 2) {
    if (shape_size_sign != 1) {
      MS_LOG(EXCEPTION) << "Output sign must be rank 1.";
    }
    if (shape_sign[0] != 1) {
      MS_LOG(EXCEPTION) << "Output sign dimension 0 must be 1.";
    }
    if (shape_size_y != 1) {
      MS_LOG(EXCEPTION) << "Output y must be rank 1.";
    }
    if (shape_y[0] != 1) {
      MS_LOG(EXCEPTION) << "Output y dimension 0 must be 1.";
    }
  } else {
    if (shape_size_sign != shape_size_x - 2) {
      MS_LOG(EXCEPTION) << "Output sign must be rank " << shape_size_x - 2;
    }
    if (shape_size_y != shape_size_x - 2) {
      MS_LOG(EXCEPTION) << "Output y must be rank " << shape_size_x - 2;
    }
    for (size_t i = 0; i < shape_size_x - 2; i++) {
      if (shape_sign[i] != shape_x[i]) {
        MS_LOG(EXCEPTION) << "Output sign and Input x dimension " << i << " must be equal.";
      }
      if (shape_y[i] != shape_x[i]) {
        MS_LOG(EXCEPTION) << "Output y and Input x dimension " << i << " must be equal.";
      }
    }
  }
}

bool LogMatrixDeterminantCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> & /*workspace*/,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat32) {
    LaunchLogMatrixDeterminant<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchLogMatrixDeterminant<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    LaunchLogMatrixDeterminant<std::complex<float>>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    LaunchLogMatrixDeterminant<std::complex<double>>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "LogMatrixDeterminant kernel data type " << TypeIdLabel(dtype_) << " not support.";
    return false;
  }
  return true;
}

template <typename T>
void LogMatrixDeterminantCPUKernel::LaunchLogMatrixDeterminant(const std::vector<AddressPtr> &inputs,
                                                               const std::vector<AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  auto input_x = reinterpret_cast<T *>(inputs[0]->addr);
  auto output_sign = reinterpret_cast<T *>(outputs[0]->addr);
  auto output_y = reinterpret_cast<T *>(outputs[1]->addr);

  auto shape_x = AnfAlgo::GetPrevNodeOutputInferShape(node_, 0);
  size_t shape_size = shape_x.size();
  int64_t m = shape_x[shape_size - 1];
  int64_t size_mm = m * m;
  typedef Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MartixXd;
  using RealT = typename Eigen::NumTraits<T>::Real;
  if (size_mm > 0) {
    size_t input_num = 1;
    for (size_t i = 0; i < shape_x.size(); i++) {
      input_num *= shape_x[i];
    }
    size_t matrix_num = input_num / size_mm;
    int64_t data_size = input_num * sizeof(T);

    if (data_size <= kParallelDataNums) {
      for (size_t i = 0; i < matrix_num; i++) {
        RealT log_abs_det = 0;
        T sign = 1;
        Eigen::Map<MartixXd> martix_x(input_x + i * m * m, m, m);
        if (martix_x.size() > 0) {
          Eigen::PartialPivLU<MartixXd> lu(martix_x);
          MartixXd LU = lu.matrixLU();
          sign = lu.permutationP().determinant();
          auto diag = LU.diagonal().array().eval();
          auto abs_diag = diag.cwiseAbs().eval();
          log_abs_det += abs_diag.log().sum();
          sign *= (diag / abs_diag).prod();
        }
        if (!Eigen::numext::isfinite(log_abs_det)) {
          sign = 0;
          log_abs_det = log_abs_det > 0 ? -std::log(RealT(0)) : std::log(RealT(0));
        }
        *(output_sign + i) = sign;
        *(output_y + i) = log_abs_det;
      }
    } else {
      auto task = [&](size_t start, size_t end) {
        for (size_t i = start; i < end; i++) {
          RealT log_abs_det = 0;
          T sign = 1;
          Eigen::Map<MartixXd> martix_x(input_x + i * m * m, m, m);
          if (martix_x.size() > 0) {
            Eigen::PartialPivLU<MartixXd> lu(martix_x);
            MartixXd LU = lu.matrixLU();
            sign = lu.permutationP().determinant();
            auto diag = LU.diagonal().array().eval();
            auto abs_diag = diag.cwiseAbs().eval();
            log_abs_det += abs_diag.log().sum();
            sign *= (diag / abs_diag).prod();
          }
          if (!Eigen::numext::isfinite(log_abs_det)) {
            sign = 0;
            log_abs_det = log_abs_det > 0 ? -std::log(RealT(0)) : std::log(RealT(0));
          }
          *(output_sign + i) = sign;
          *(output_y + i) = log_abs_det;
        }
      };
      CPUKernelUtils::ParallelFor(task, matrix_num);
    }
  }
}
}  // namespace kernel
}  // namespace mindspore

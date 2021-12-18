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

#include "backend/kernel_compiler/cpu/tridiagonal_matmul_cpu_kernel.h"
#include "Eigen/Core"
#include "Eigen/LU"
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr uint32_t kInputNum = 4;
constexpr uint32_t kOutputNum = 1;
}  // namespace

void TridiagonalMatMulCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
}

bool TridiagonalMatMulCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> & /* workspace */,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);

  if (dtype_ == kNumberTypeFloat16) {
    LaunchTridiagonalMatMul<Eigen::half>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat32) {
    LaunchTridiagonalMatMul<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchTridiagonalMatMul<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    LaunchTridiagonalMatMul<std::complex<float>>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    LaunchTridiagonalMatMul<std::complex<double>>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "TridiagonalMatMul kernel data type " << TypeIdLabel(dtype_) << " not support.";
    return false;
  }
  return true;
}

template <typename T>
void TridiagonalMatMulCPUKernel::LaunchTridiagonalMatMul(const std::vector<AddressPtr> &inputs,
                                                         const std::vector<AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  T *superdiag_ptr = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(superdiag_ptr);
  T *maindiag_ptr = reinterpret_cast<T *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(maindiag_ptr);
  T *subdiag_ptr = reinterpret_cast<T *>(inputs[2]->addr);
  MS_EXCEPTION_IF_NULL(subdiag_ptr);
  T *rhs_ptr = reinterpret_cast<T *>(inputs[3]->addr);
  MS_EXCEPTION_IF_NULL(rhs_ptr);
  T *y_ptr = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(y_ptr);
  auto superdiag_shape = AnfAlgo::GetInputDeviceShape(node_, 0);
  auto maindiag_shape = AnfAlgo::GetInputDeviceShape(node_, 1);
  auto subdiag_shape = AnfAlgo::GetInputDeviceShape(node_, 2);
  auto rhs_shape = AnfAlgo::GetInputDeviceShape(node_, 3);
  constexpr int position_row = 2;
  constexpr int is_matrix = 2;
  constexpr int position_col = 1;
  if (rhs_shape.size() < is_matrix) {
    MS_LOG(EXCEPTION) << "Input[rhs] rank must be greater than 2.";
  }
  if ((superdiag_shape != maindiag_shape && maindiag_shape == subdiag_shape) || 
     (maindiag_shape != superdiag_shape && superdiag_shape == subdiag_shape) ||
     (subdiag_shape != maindiag_shape && maindiag_shape == superdiag_shape)) {
    MS_LOG(EXCEPTION) << "invalid diagonals shape";
  }
  if (superdiag_shape[superdiag_shape.size() - position_col] != rhs_shape[rhs_shape.size() - position_row] ||
      maindiag_shape[maindiag_shape.size() - position_col] != rhs_shape[rhs_shape.size() - position_row] ||
      subdiag_shape[subdiag_shape.size() - position_col] != rhs_shape[rhs_shape.size() - position_row]) {
    MS_LOG(EXCEPTION) << "invalid input size";
  }
  int64_t rhs_shape_num = rhs_shape.size() - is_matrix;
  for (int64_t i = 0; i < rhs_shape_num; i++) {
    if (superdiag_shape[i] != rhs_shape[i]) {
      MS_LOG(EXCEPTION) << "invalid rhs shape";
      i = rhs_shape_num;
    }
  }
  int64_t m = rhs_shape[rhs_shape.size() - position_row];
  int64_t n = rhs_shape[rhs_shape.size() - position_col];
  int64_t size_mn = m * n;
  using VectorMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>;
  using MatrixMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  if (size_mn > 0) {
    size_t rhs_num = 1;
    for (size_t i = 0; i < rhs_shape.size(); i++) {
      rhs_num *= rhs_shape[i];
    }
    size_t rhs_matrix_num = rhs_num / size_mn;
    for (size_t i = 0; i < rhs_matrix_num; i++) {
      VectorMap superdiag(superdiag_ptr + i * m, m, 1);
      VectorMap maindiag(maindiag_ptr + i * m, m, 1);
      VectorMap subdiag(subdiag_ptr + i * m, m, 1);
      MatrixMap rhs(rhs_ptr + i * m *n, m, n);
      MatrixMap y(y_ptr + i * m *n, m, n);
      y.array() = rhs.array().colwise() * maindiag.array();
      for (int64_t j = 0; j < m - 1; j++) {
        y.array().row(j) += rhs.array().row(j + 1) * superdiag(j);
        y.array().row(j + 1) += rhs.array().row(j) * subdiag(j + 1);
      }
    }
  }
}
}  // namespace kernel
}  // namespace mindspore

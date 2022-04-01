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

#include "plugin/device/cpu/kernel/matrix_solve_cpu_kernel.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "Eigen/Core"
#include "Eigen/LU"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputSize = 2;
constexpr size_t kOutputSize = 1;
constexpr int64_t kParallelDataNumSameShape = 8 * 1024;
}  // namespace

void MatrixSolveCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  node_wpt_ = kernel_node;
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto input0_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
  auto input1_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
  constexpr int position_row = 2;
  constexpr int is_matrix = 2;
  constexpr int position_col = 1;
  if (input0_shape[input0_shape.size() - position_col] != input0_shape[input0_shape.size() - position_row]) {
    MS_LOG(EXCEPTION) << "Input[matrix] must be a square matrix.";
  }
  if (input0_shape.size() < is_matrix) {
    MS_LOG(EXCEPTION) << "Input[rhs] must be a matrix.";
  }
  if (input0_shape[input0_shape.size() - position_col] != input1_shape[input1_shape.size() - position_row]) {
    MS_LOG(EXCEPTION) << "Input matrix and rhs are incompatible.";
  }
}

bool MatrixSolveCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                  const std::vector<kernel::AddressPtr> &,
                                  const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputSize, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputSize, kernel_name_);

  if (dtype_ == kNumberTypeFloat32) {
    LaunchMatrixSolve<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchMatrixSolve<double>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex64) {
    LaunchMatrixSolve<std::complex<float>>(inputs, outputs);
  } else if (dtype_ == kNumberTypeComplex128) {
    LaunchMatrixSolve<std::complex<double>>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "MatrixSolve kernel data type " << TypeIdLabel(dtype_) << " not support.";
    return false;
  }
  return true;
}

template <typename T>
void MatrixSolveCpuKernelMod::LaunchMatrixSolve(const std::vector<AddressPtr> &inputs,
                                             const std::vector<AddressPtr> &outputs) {
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "node_wpt_ is expired.";
  }
  T *input0_ptr = reinterpret_cast<T *>(inputs[0]->addr);
  T *input1_ptr = reinterpret_cast<T *>(inputs[1]->addr);
  T *output_ptr = reinterpret_cast<T *>(outputs[0]->addr);
  auto input0_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 0);
  auto input1_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node_, 1);
  constexpr int position_col = 1;
  int64_t m = input0_shape[input0_shape.size() - position_col];
  int64_t size_mm = m * m;
  int64_t k = input1_shape[input1_shape.size() - position_col];
  adjoint__ = common::AnfAlgo::GetNodeAttr<bool>(node_, "adjoint");
  typedef Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> MartixXd;
  if (size_mm > 0) {
    size_t input_num = 1;
    for (size_t i = 0; i < input0_shape.size(); i++) {
      input_num *= input0_shape[i];
    }
    size_t matrix_num = input_num / size_mm;
    int64_t data_size = input_num * sizeof(T);
    auto task = [&](size_t start, size_t end) {
      for (size_t i = start; i < end; i++) {
        Eigen::Map<MartixXd> input0(input0_ptr + i * m * m, m, m);
        Eigen::Map<MartixXd> input1(input1_ptr + i * m * k, m, k);
        Eigen::Map<MartixXd> output(output_ptr + i * m * k, m, k);
        Eigen::PartialPivLU<MartixXd> lu_decomposition(input0.rows());
        if (adjoint__) {
          lu_decomposition.compute(input0.adjoint());
        } else {
          lu_decomposition.compute(input0);
        }
        using RealScalar = typename Eigen::NumTraits<T>::Real;
        RealScalar pivot = lu_decomposition.matrixLU().diagonal().cwiseAbs().minCoeff();
        if (pivot <= RealScalar(0)) {
          MS_LOG(EXCEPTION) << "Input matrix is not invertible.";
        }
        output.noalias() = lu_decomposition.solve(input1);
      }
    };
    if (data_size >= kParallelDataNumSameShape) {
      CPUKernelUtils::ParallelFor(task, matrix_num);
    } else {
      task(0, matrix_num);
    }
  }
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, MatrixSolve, MatrixSolveCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

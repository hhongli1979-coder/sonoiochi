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
#include "plugin/device/cpu/kernel/cholesky_grad_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kInputNum = 2;
constexpr size_t kOutputNum = 1;
constexpr size_t kIndexoff1 = 1;
constexpr size_t kIndexoff2 = 2;
constexpr int64_t kParallel = 16;
int64_t get_element_num(const std::vector<int64_t> &shape) {
  int64_t size = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    size *= shape[i];
  }
  return size;
}
}  // namespace

void CholeskyGradCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  x_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  grad_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  y_shape_ = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputNum, kernel_name_);
  size_t x_dims = x_shape_.size();
  size_t grad_dims = grad_shape_.size();
  size_t y_dims = y_shape_.size();
  if (x_dims != grad_dims) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", x and grad should have same dims, but got" << x_dims << " and "
                      << grad_dims << ".";
  }
  if (x_dims != y_dims) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", input and output should have same dims, but got" << x_dims
                      << " and " << y_dims << ".";
  }
  size_t dims = x_dims;
  if (x_shape_[dims - kIndexoff1] != x_shape_[dims - kIndexoff2]) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", x's last two dim size should be same, but got"
                      << x_shape_[dims - kIndexoff2] << " and " << x_shape_[dims - kIndexoff1] << ".";
  }
  if (grad_shape_[dims - kIndexoff1] != grad_shape_[dims - kIndexoff2]) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", grad's last two dim size should be same, but got"
                      << grad_shape_[dims - kIndexoff2] << " and " << grad_shape_[dims - kIndexoff1] << ".";
  }
  if (y_shape_[dims - kIndexoff1] != y_shape_[dims - kIndexoff2]) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", output's last two dim size should be same, but got"
                      << y_shape_[dims - kIndexoff2] << " and " << y_shape_[dims - kIndexoff1] << ".";
  }
  if (grad_shape_[dims - kIndexoff1] != x_shape_[dims - kIndexoff1]) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << "x and grad's last dim size should be same, but got"
                      << x_shape_[dims - kIndexoff1] << " and " << grad_shape_[dims - kIndexoff1] << ".";
  }
  if (y_shape_[dims - kIndexoff1] != x_shape_[dims - kIndexoff1]) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_ << "x and output's last dim size should be same, but got"
                      << x_shape_[dims - kIndexoff1] << " and " << y_shape_[dims - kIndexoff1] << ".";
  }
}

bool CholeskyGradCpuKernelMod::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &,
                                      const std::vector<kernel::AddressPtr> &outputs) {
  if (dtype_ == kNumberTypeFloat32) {
    LaunchKernel<float>(inputs, outputs);
  } else if (dtype_ == kNumberTypeFloat64) {
    LaunchKernel<double>(inputs, outputs);
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of 'var' should be Float32 or Float64, but got "
                      << TypeIdToType(dtype_)->ToString();
  }
  return true;
}

template <typename T>
void CholeskyGradCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  auto l_ptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto grad_ptr = reinterpret_cast<T *>(inputs[1]->addr);
  auto y_ptr = reinterpret_cast<T *>(outputs[0]->addr);
  int64_t n = SizeToLong(x_shape_[x_shape_.size() - 1]);
  int64_t data_num = SizeToLong(get_element_num(x_shape_));
  const int64_t mat_size = n * n;
  const int64_t batch = data_num / mat_size;
  const int64_t kParallelDataNum = kParallel * mat_size;
  if (data_num >= kParallelDataNum) {
    auto shard_cholesky_grad = [l_ptr, grad_ptr, y_ptr, mat_size, n, this](int64_t start, int64_t end) {
      for (int64_t i = start; i < end; i++) {
        ComputeMatrix(l_ptr + i * mat_size, grad_ptr + i * mat_size, y_ptr + i * mat_size, n);
      }
    };
    ParallelLaunchAutoSearch(shard_cholesky_grad, data_num, this, &parallel_search_info_);
  } else {
    for (int64_t i = 0; i < batch; i++) {
      ComputeMatrix(l_ptr + i * mat_size, grad_ptr + i * mat_size, y_ptr + i * mat_size, n);
    }
  }
}

template <typename T>
void CholeskyGradCpuKernel::ComputeMatrix(T *lptr, T *gradptr, T *outputptr, int64_t n) {
  // Algorithm only depends on lower triangular half on input_matrix_l.
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> input_matrix_l =
    eigenl.template triangularView<Eigen::Lower>();
  // Algorithm only depends on lower triangular half on input_matrix_grad.
  output_matrix = eigengrad.template triangularView<Eigen::Lower>();
  const int64_t kMatrixSize = input_matrix_l.rows();
  const int64_t kMaxBlockSize = 32;

  for (int64_t block_end = kMatrixSize; block_end > 0; block_end -= kMaxBlockSize) {
    const int64_t block_begin = std::max(int64_t{0}, block_end - kMaxBlockSize);
    const int64_t block_size = block_end - block_begin;
    const int64_t trailing_size = kMatrixSize - block_end;
    auto B = input_matrix_l.block(block_end, 0, trailing_size, block_begin);
    auto B_bar = output_matrix.block(block_end, 0, trailing_size, block_begin);
    auto C = input_matrix_l.block(block_end, block_begin, trailing_size, block_size);
    auto C_bar = output_matrix.block(block_end, block_begin, trailing_size, block_size);
    auto D = input_matrix_l.block(block_begin, block_begin, block_size, block_size);
    auto D_bar = output_matrix.block(block_begin, block_begin, block_size, block_size);
    auto R = input_matrix_l.block(block_begin, 0, block_size, block_begin);
    auto R_bar = output_matrix.block(block_begin, 0, block_size, block_begin);

    C_bar = D.adjoint().template triangularView<Eigen::Upper>().solve(C_bar.adjoint()).adjoint();
    D_bar -= (C_bar.adjoint() * C).template triangularView<Eigen::Lower>();
    B_bar -= C_bar * R;
    R_bar -= C_bar.adjoint() * B;
    CholeskyGradUnblocked<T>(D, D_bar);
    R_bar -= (D_bar + D_bar.adjoint()) * R;
  }
  T half = 0.5;
  output_matrix = (half * (output_matrix + output_matrix.transpose())).eval();
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      *(outputptr + i * n + j) = output_matrix(i, j);
    }
  }
}

template <typename T>
void CholeskyGradCpuKernel::CholeskyGradUnblocked(
  const Eigen::Ref<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> &l_block,
  Eigen::Ref<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> grad_block) {
  const int64_t kMatrixSize = l_block.rows();
  T division = 2.;
  for (int64_t k = kMatrixSize - 1; k >= 0; k--) {
    const int64_t number_rows_B = kMatrixSize - (k + 1);
    const int64_t number_rows_r_stack_B = number_rows_B + 1;
    auto r = l_block.block(k, 0, 1, k);
    auto r_bar = grad_block.block(k, 0, 1, k);
    auto d = l_block(k, k);  // This needs to be a scalar rather than a view.
    auto d_bar = grad_block.block(k, k, 1, 1);
    // B is not included explicitly because it is not used on its own.
    auto B_bar = grad_block.block(k + 1, 0, number_rows_B, k);
    auto c = l_block.block(k + 1, k, number_rows_B, 1);
    auto c_bar = grad_block.block(k + 1, k, number_rows_B, 1);
    // Result of vertical stacking d_bar and c_bar.
    auto d_stack_c_bar = grad_block.block(k, k, number_rows_r_stack_B, 1);
    // Result of vertical stacking of r and B.
    auto r_stack_B = l_block.block(k, 0, number_rows_r_stack_B, k);
    d_bar -= (c.adjoint() * c_bar) / d;
    d_stack_c_bar /= d;
    r_bar -= d_stack_c_bar.adjoint() * r_stack_B;
    B_bar -= c_bar * r;
    d_bar /= division;
  }
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, CholeskyGrad, CholeskyGradCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

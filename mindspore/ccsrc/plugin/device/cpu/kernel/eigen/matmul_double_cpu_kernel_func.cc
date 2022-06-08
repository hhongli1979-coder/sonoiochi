/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/eigen/matmul_double_cpu_kernel_func.h"
#include <Eigen/Dense>
#include <vector>
#include <complex>
#include "unsupported/Eigen/CXX11/Tensor"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatMulInputsNum = 2;
constexpr size_t kMatMulOutputsNum = 1;
constexpr auto kAMatrixDimNum = 2;
const size_t kIndexOffset2 = 2;
const size_t kIndexOffset1 = 1;
const size_t kInputIndex1 = 1;
const size_t kParallelDataNum = 1024;

size_t get_element_num(const std::vector<int64_t> &shape) {
  size_t size = 1;
  for (size_t i = 0; i < shape.size(); i++) {
    size *= static_cast<int64_t>(shape[i]);
  }
  return size;
}
using Eigen::ColMajor;
using Eigen::Map;
using Eigen::MatrixBase;
using Eigen::Ref;
using Eigen::RowMajor;
template <int Major>
using DoubleMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Major>;
}  // namespace

template <typename Derived>
inline void matmul_b(const MatrixBase<Derived> &A, double *b_addr, double *output_addr, size_t b_row_, size_t b_col_,
                     size_t out_row_, size_t out_col_, bool trans_b) {
  Map<DoubleMatrix<RowMajor>> output(output_addr, out_row_, out_col_);
  if (trans_b) {
    Map<DoubleMatrix<ColMajor>> b(b_addr, b_col_, b_row_);
    output.noalias() = A * b;
  } else {
    Map<DoubleMatrix<RowMajor>> b(b_addr, b_row_, b_col_);
    output.noalias() = A * b;
  }
}

template <typename T>
void MatmulDoubleCpuKernelFunc::MatMul(const std::vector<kernel::AddressPtr> &inputs,
                                       const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatMulInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatMulOutputsNum, kernel_name_);
  const auto a_addr = reinterpret_cast<T *>(inputs[0]->addr);
  const auto b_addr = reinterpret_cast<T *>(inputs[1]->addr);
  auto output_addr = reinterpret_cast<T *>(outputs[0]->addr);

  using MatrixMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  MatrixMap input0(a_addr, a_row_, a_col_);
  MatrixMap input1(b_addr, b_row_, b_col_);
  MatrixMap output(output_addr, out_row_, out_col_);
  if (trans_a_) {
    if (trans_b_) {
      output.noalias() = input0.transpose() * input1.transpose();
    } else {
      output.noalias() = input0.transpose() * input1;
    }
  } else {
    if (trans_b_) {
      output.noalias() = input0 * input1.transpose();
    } else {
      output.noalias() = input0 * input1;
    }
  }
}

template <typename T>
void MatmulDoubleCpuKernelFunc::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                             const std::vector<kernel::AddressPtr> &outputs) {
  if (input0_size_ >= kParallelDataNum) {
    Compute1<T>(inputs, outputs);
  } else {
    Compute2<T>(inputs, outputs);
  }
}

template <typename T>
void MatmulDoubleCpuKernelFunc::Compute1(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  auto *input0_data = reinterpret_cast<T *>(inputs[0]->addr);
  auto *input1_data = reinterpret_cast<T *>(inputs[kInputIndex1]->addr);
  auto *output_data = reinterpret_cast<T *>(outputs[0]->addr);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> map1[num_batches_];
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> map2[num_batches_];
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> map_output[num_batches_];
  auto shared_batchmatmul = [this, &map1, &map2, &map_output, &input0_data, &input1_data, &output_data](size_t start,
                                                                                                        size_t end) {
    for (size_t batch = start; batch < end; ++batch) {
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> matrix1(map1_l_, map1_r_);
      map1[batch].resize(map1_l_, map1_r_);
      for (size_t i = 0; i < map1_l_; i++) {
        for (size_t j = 0; j < map1_r_; j++) {
          map1[batch](i, j) = input0_data[batch * map1_l_ * map1_r_ + i * map1_r_ + j];
        }
      }
      map2[batch].resize(map2_l_, map2_r_);
      for (size_t i = 0; i < map2_l_; i++) {
        for (size_t j = 0; j < map2_r_; j++) {
          map2[batch](i, j) = input1_data[batch * map2_l_ * map2_r_ + i * map2_r_ + j];
        }
      }
      if (trans_a_) {
        if (trans_b_) {
          map_output[batch] = map1[batch].adjoint() * map2[batch].adjoint();
        } else {
          map_output[batch] = map1[batch].adjoint() * map2[batch];
        }
      } else {
        if (trans_b_) {
          map_output[batch] = map1[batch] * map2[batch].adjoint();
        } else {
          map_output[batch] = map1[batch] * map2[batch];
        }
      }
      map_output[batch].resize(num_rows_, num_cols_);
      for (size_t i = 0; i < num_rows_; ++i) {
        for (size_t j = 0; j < num_cols_; ++j) {
          output_data[batch * num_rows_ * num_cols_ + i * num_cols_ + j] = map_output[batch](i, j);
        }
      }
    }
  };
  ParallelLaunchAutoSearch(shared_batchmatmul, num_batches_, this, &parallel_search_info_);
}

template <typename T>
void MatmulDoubleCpuKernelFunc::Compute2(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> map1(map1_l_, map1_r_);
  auto *input0_data = reinterpret_cast<T *>(inputs[0]->addr);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> map2(map2_l_, map2_r_);
  auto *input1_data = reinterpret_cast<T *>(inputs[kInputIndex1]->addr);
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> map_output(num_rows_, num_cols_);
  auto *output_data = reinterpret_cast<T *>(outputs[0]->addr);
  for (size_t batch = 0; batch < static_cast<size_t>(num_batches_); ++batch) {
    for (size_t i = 0; i < map1_l_; i++) {
      for (size_t j = 0; j < map1_r_; j++) {
        map1(i, j) = input0_data[batch * map1_l_ * map1_r_ + i * map1_r_ + j];
      }
    }
    for (size_t i = 0; i < map2_l_; i++) {
      for (size_t j = 0; j < map2_r_; j++) {
        map2(i, j) = input1_data[batch * map2_l_ * map2_r_ + i * map2_r_ + j];
      }
    }
    if (trans_a_) {
      if (trans_b_) {
        map_output = map1.adjoint() * map2.adjoint();
      } else {
        map_output = map1.adjoint() * map2;
      }
    } else {
      if (trans_b_) {
        map_output = map1 * map2.adjoint();
      } else {
        map_output = map1 * map2;
      }
    }
    for (size_t i = 0; i < num_rows_; ++i) {
      for (size_t j = 0; j < num_cols_; ++j) {
        output_data[batch * num_rows_ * num_cols_ + i * num_cols_ + j] = map_output(i, j);
      }
    }
  }
}

void MatmulDoubleCpuKernelFunc::InitFunc(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  std::vector<int64_t> a_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<int64_t> b_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  std::vector<int64_t> out_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

  trans_a_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_A);
  trans_b_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_B);

  a_size_ = a_shape.size();
  a_row_ = a_shape[kDim0];
  a_col_ = a_shape[kDim1];
  b_row_ = b_shape[kDim0];
  b_col_ = b_shape[kDim1];
  out_row_ = out_shape[kDim0];
  out_col_ = out_shape[kDim1];
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);

  x1_dim_ = trans_a_ ? a_shape.size() - kIndexOffset2 : a_shape.size() - kIndexOffset1;
  x2_dim_ = trans_b_ ? b_shape.size() - kIndexOffset1 : b_shape.size() - kIndexOffset2;

  map1_l_ = a_shape[a_shape.size() - kIndexOffset2];
  map1_r_ = a_shape[a_shape.size() - kIndexOffset1];

  map2_l_ = b_shape[b_shape.size() - kIndexOffset2];
  map2_r_ = b_shape[b_shape.size() - kIndexOffset1];

  rows_dim_ = trans_a_ ? a_shape.size() - kIndexOffset1 : a_shape.size() - kIndexOffset2;
  cols_dim_ = trans_b_ ? b_shape.size() - kIndexOffset2 : b_shape.size() - kIndexOffset1;

  num_rows_ = a_shape[rows_dim_];
  num_cols_ = b_shape[cols_dim_];

  size_t num_element = get_element_num(out_shape);
  num_batches_ = num_element / (num_rows_ * num_cols_);
  input0_size_ = get_element_num(a_shape);

  x1_dim_ = trans_a_ ? a_shape.size() - kIndexOffset2 : a_shape.size() - kIndexOffset1;
  x2_dim_ = trans_b_ ? b_shape.size() - kIndexOffset1 : b_shape.size() - kIndexOffset2;
  if (kernel_name_ == "BatchMatMul") {
    if (a_shape.size() <= kIndexOffset1) {
      MS_LOG(EXCEPTION) << "For " << kernel_name_ << ", input[x1] must be a matrix or higher, but got "
                        << a_shape.size() << "-D.";
    }
    if (b_shape.size() <= kIndexOffset1) {
      MS_LOG(EXCEPTION) << "For " << kernel_name_ << " input[x2] must be a matrix or higher, but got " << b_shape.size()
                        << "-D.";
    }
    if (a_shape[x1_dim_] != b_shape[x2_dim_]) {
      MS_LOG(EXCEPTION) << "For " << kernel_name_ << " matrix size incompatible, input[x1] dim " << x1_dim_
                        << "must be same with input[x2] dim " << x2_dim_ << ", but got " << a_shape[x1_dim_] << " and "
                        << b_shape[x2_dim_] << ".";
    }
    if (a_shape.size() != b_shape.size()) {
      MS_LOG(EXCEPTION) << "For " << kernel_name_ << " input[x1]'s dim size must be equal with input[x2]'s dim size,"
                        << " but got " << a_shape.size() << "-D and " << b_shape.size() << "-D.";
    }
    for (size_t i = 0; i < a_shape.size() - kIndexOffset2; i++) {
      if (a_shape[i] != b_shape[i]) {
        MS_LOG(EXCEPTION) << "For " << kernel_name_ << " the dim " << i << " of input[x1] and input[x2] must be equal,"
                          << " but got " << a_shape[i] << " and " << b_shape[i] << ".";
      }
      if (a_shape[i] != out_shape[i]) {
        MS_LOG(EXCEPTION) << "For " << kernel_name_ << " the dim " << i << " of input[x1] and output is not equal,"
                          << " but got " << a_shape[i] << " and " << out_shape[i] << ".";
      }
    }
  }
}

bool MatmulDoubleCpuKernelFunc::RunFunc(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> &,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  if (a_size_ == kAMatrixDimNum) {
    if (dtype_ == kNumberTypeInt32) {
      MatMul<int32_t>(inputs, outputs);
    } else if (dtype_ == kNumberTypeFloat64) {
      MatMul<double>(inputs, outputs);
    } else if (dtype_ == kNumberTypeComplex64) {
      MatMul<complex64>(inputs, outputs);
    } else if (dtype_ == kNumberTypeComplex128) {
      MatMul<complex128>(inputs, outputs);
    }
  } else {
    if (dtype_ == kNumberTypeFloat32) {
      LaunchKernel<float>(inputs, outputs);
    } else if (dtype_ == kNumberTypeFloat64) {
      LaunchKernel<double>(inputs, outputs);
    } else if (dtype_ == kNumberTypeFloat16) {
      LaunchKernel<Eigen::half>(inputs, outputs);
    } else if (dtype_ == kNumberTypeInt32) {
      LaunchKernel<int32_t>(inputs, outputs);
    } else if (dtype_ == kNumberTypeInt64) {
      LaunchKernel<int64_t>(inputs, outputs);
    } else if (dtype_ == kNumberTypeComplex64) {
      LaunchKernel<std::complex<float>>(inputs, outputs);
    } else if (dtype_ == kNumberTypeComplex128) {
      LaunchKernel<std::complex<double>>(inputs, outputs);
    } else {
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << " the dtype of inputs should be one of float32, float64, half,"
                        << "int32, int64, complex64, complex128, but got" << TypeIdToType(dtype_)->ToString();
    }
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore

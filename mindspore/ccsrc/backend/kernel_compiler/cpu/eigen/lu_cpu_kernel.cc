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

#include "backend/kernel_compiler/cpu/eigen/lu_cpu_kernel.h"
#include <vector>
#include <cmath>
#include "backend/kernel_compiler/cpu/eigen/eigen_common_utils.h"
#include "utils/ms_utils.h"
#include "Eigen/Dense"
#include "Eigen/LU"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kLUInputsNum = 1;
constexpr size_t kLUaIndex = 0;
constexpr size_t kLUOutputsNum = 3;
constexpr size_t kLuIndex = 0;
constexpr size_t kPivotsIndex = 1;
constexpr size_t kPermutationIndex = 2;
constexpr size_t kLUDefaultShape = 1;
constexpr size_t kRowIndex = 2;
constexpr size_t kColIndex = 1;
constexpr int kZeroThreshold = INT32_MIN;
}  // namespace

template <typename T>
void LUCPUKernel<T>::InitMatrixInfo(const std::vector<size_t> &shape, size_t *row, size_t *col) {
  if (shape.empty()) {
    MS_LOG_EXCEPTION << kernel_name_ << "shape is invalid.";
  }
  if (shape.size() == kLUDefaultShape) {
    *row = shape.front();
    *col = 1;
  } else {
    *row = shape.at(shape.size() - kRowIndex);
    *col = shape.at(shape.size() - kColIndex);
  }
}

template <typename T>
void LUCPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  dtype_ = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kLUInputsNum, kernel_name_);
  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kLUOutputsNum, kernel_name_);
  auto a_shape = AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kLUaIndex);
  InitMatrixInfo(a_shape, &a_row_, &a_col_);
  auto lu_shape = AnfAlgo::GetOutputInferShape(kernel_node, kLuIndex);
  InitMatrixInfo(lu_shape, &lu_row_, &lu_col_);
  auto pivots_shape = AnfAlgo::GetOutputInferShape(kernel_node, kPivotsIndex);
  InitMatrixInfo(pivots_shape, &pivots_row_, &pivots_col_);
  auto permutation_shape = AnfAlgo::GetOutputInferShape(kernel_node, kPermutationIndex);
  InitMatrixInfo(permutation_shape, &permutation_row_, &permutation_col_);
}

template <typename T>
void LUCPUKernel<T>::InitInputOutputSize(const CNodePtr &kernel_node) {
  CPUKernel::InitInputOutputSize(kernel_node);
  size_t per_wk_size = pivots_row_ * sizeof(int);
  size_t lu_size = lu_col_ * sizeof(T);
  (void)workspace_size_list_.emplace_back(lu_size);
  (void)workspace_size_list_.emplace_back(per_wk_size);
}

template <typename T>
T LUCPUKernel<T>::PermutatedValue(const T *lu_value, const int *per, size_t i, size_t j) {
  const T *pered_lu_value = lu_value + per[i] * lu_col_ + j;
  return *pered_lu_value;
}

template <typename T>
bool LUCPUKernel<T>::UpdatePermutation(T *lu_value, int *per, size_t k, size_t rows) {
  int max_major_value = kZeroThreshold;
  int max_major_index = 0;
  for (size_t i = k; i < rows; ++i) {
    T value = PermutatedValue(lu_value, per, i, k);
    T abs_value = std::abs(value);
    if (abs_value > max_major_value) {
      max_major_value = abs_value;
      max_major_index = i;
    }
  }
  size_t per_k = per[k];
  per[k] = max_major_index;
  per[max_major_index] = per_k;
  return max_major_index != 0;
}

template <typename T>
void LUCPUKernel<T>::UpdateLu(T *lu_value, const int *per, size_t i, size_t j, const T &value) {
  T *pered_lu_value = lu_value + per[i] * lu_col_ + j;
  *pered_lu_value = value;
}

template <typename T>
bool LUCPUKernel<T>::FullLu(const std::vector<kernel::AddressPtr> &inputs,
                            const std::vector<kernel::AddressPtr> &workspace,
                            const std::vector<kernel::AddressPtr> &outputs) {
  T *a_value = reinterpret_cast<T *>(inputs[kLUaIndex]->addr);
  T *lu_value = reinterpret_cast<T *>(outputs[kLuIndex]->addr);
  int *permutation_value = reinterpret_cast<int *>(outputs[kPermutationIndex]->addr);
  int *per_value = reinterpret_cast<int *>(outputs[kPivotsIndex]->addr);
  T *lu_wk = reinterpret_cast<T *>(workspace[kLuIndex]->addr);
  int *per_wk = reinterpret_cast<int *>(workspace[kPivotsIndex]->addr);
  for (size_t i = 0; i < pivots_row_; ++i) {
    per_value[i] = i;
  }

  // 1. memcpy input to output
  (void)memcpy_s(lu_value, lu_row_ * lu_col_ * sizeof(T), a_value, a_row_ * a_col_ * sizeof(T));
  int s = std::min(a_row_, a_col_);
  // 2. do lu decompose inplace
  for (int k = 0; k < s; ++k) {
    // 2.1 choose major element of current col
    if (!UpdatePermutation(lu_value, per_value, k, lu_row_)) {
      continue;
    }
    // 2.2 major element x --> (1/x)
    T value = static_cast<T>(1.0 / static_cast<double>(PermutatedValue(lu_value, per_value, k, k)));
    // 2.3 change major col values
    for (size_t i = k + 1; i < lu_row_; ++i) {
      T y = static_cast<T>(PermutatedValue(lu_value, per_value, i, k) * value);
      UpdateLu(lu_value, per_value, i, k, y);
    }

    // 2.4 Gauss elimination core
    for (size_t i = k + 1; i < lu_row_; ++i) {
      for (size_t j = k + 1; j < lu_col_; ++j) {
        T y = static_cast<T>(PermutatedValue(lu_value, per_value, i, j) -
                             PermutatedValue(lu_value, per_value, i, k) * PermutatedValue(lu_value, per_value, k, j));
        UpdateLu(lu_value, per_value, i, j, y);
      }
    }
  }
  // 3. calculate final lu
  (void)memcpy_s(per_wk, pivots_row_ * sizeof(int), per_value, pivots_row_ * sizeof(int));
  for (size_t i = 0; i < lu_row_; ++i) {
    if (per_wk[i] == i) {
      continue;
    }
    T *lu_i_row = lu_value + i * lu_col_;
    T *lu_per_row = lu_value + per_wk[i] * lu_col_;
    (void)memcpy_s(lu_wk, lu_col_ * sizeof(T), lu_i_row, lu_col_ * sizeof(T));
    (void)memcpy_s(lu_i_row, lu_col_ * sizeof(T), lu_per_row, lu_col_ * sizeof(T));
    (void)memcpy_s(lu_per_row, lu_col_ * sizeof(T), lu_wk, lu_col_ * sizeof(T));
    per_wk[i] = i;
    per_wk[per_value[i]] = per_value[i];
  }
  // 4. calculate final permutation matrix
  for (size_t i = 0; i < pivots_row_; ++i) {
    int position = per_value[i];
    int *per_addr = permutation_value + i * lu_col_ + position;
    *per_addr = 1;
  }
}

template <typename T>
bool LUCPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                            const std::vector<kernel::AddressPtr> &workspace,
                            const std::vector<kernel::AddressPtr> &outputs) {
  T *a_value = reinterpret_cast<T *>(inputs[kLUaIndex]->addr);
  Map<Matrix<T, RowMajor>> input_a(a_value, a_row_, a_col_);

  T *lu_value = reinterpret_cast<T *>(outputs[kLuIndex]->addr);
  Map<Matrix<T, RowMajor>> output_lu(lu_value, lu_row_, lu_col_);
  int *pivots_value = reinterpret_cast<int *>(outputs[kPivotsIndex]->addr);
  int *permutation_value = reinterpret_cast<int *>(outputs[kPermutationIndex]->addr);
  Map<Matrix<int, RowMajor>> output_permutation(permutation_value, permutation_row_, permutation_col_);

  if (a_row_ == a_col_) {
    // partial_piv_lu
    auto partial_lu = input_a.lu();
    auto partial_p = partial_lu.permutationP();
    output_lu.noalias() = partial_lu.matrixLU();
    output_permutation.noalias() = partial_p.toDenseMatrix();
    // calculate permutation array from permutation matrix to indicate scipy's pivots.
    for (int i = 0; i < static_cast<int>(output_permutation.rows()); ++i) {
      if (output_permutation(i, i) != 0) {
        pivots_value[i] = i;
        continue;
      }
      for (int j = 0; j < static_cast<int>(output_permutation.cols()); ++j) {
        if (output_permutation(i, j) != 0) {
          pivots_value[i] = j;
          break;
        }
      }
    }
    // here, we note that eigen calculate permutation matrix is col major, so transpose it to row major,
    // but permutation array is based on permutation matrix before transposed, which is consistent to scipy and jax.
    output_permutation.transposeInPlace();
  } else {
    // full_piv_lu pure implement for A =  P L U
    FullLu(inputs, workspace, outputs);
  }
  if (output_lu.RowsAtCompileTime != 0 && output_lu.ColsAtCompileTime != 0 && output_permutation.size() != 0) {
    return true;
  }
  MS_LOG_EXCEPTION << kernel_name_ << " output lu shape invalid.";
}
}  // namespace kernel
}  // namespace mindspore

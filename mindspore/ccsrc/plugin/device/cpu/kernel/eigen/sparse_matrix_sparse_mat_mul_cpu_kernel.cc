/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/eigen/sparse_matrix_sparse_mat_mul_cpu_kernel.h"
#include <algorithm>
#include <complex>
#include <vector>
#include <utility>
#include "plugin/device/cpu/kernel/eigen/eigen_common_utils.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr int64_t kInputsNum = 10;
constexpr int64_t kOutputsNum = 5;
constexpr int64_t kInputIndex0 = 0;
constexpr int64_t kInputIndex1 = 1;
constexpr int64_t kInputIndex2 = 2;
constexpr int64_t kInputIndex3 = 3;
constexpr int64_t kInputIndex4 = 4;
constexpr int64_t kInputIndex5 = 5;
constexpr int64_t kInputIndex6 = 6;
constexpr int64_t kInputIndex7 = 7;
constexpr int64_t kInputIndex8 = 8;
constexpr int64_t kInputIndex9 = 9;
constexpr int64_t kOutputIndex0 = 0;
constexpr int64_t kOutputIndex1 = 1;
constexpr int64_t kOutputIndex2 = 2;
constexpr int64_t kOutputIndex3 = 3;
constexpr int64_t kOutputIndex4 = 4;
constexpr char ADJOINT_A[] = "adjoint_a";
constexpr char ADJOINT_B[] = "adjoint_b";

inline KernelAttr ADD_KERNEL(TypeId indiceT, TypeId valueT) {
  return KernelAttr()
    .AddInputAttr(indiceT)
    .AddInputAttr(indiceT)
    .AddInputAttr(indiceT)
    .AddInputAttr(indiceT)
    .AddInputAttr(valueT)
    .AddInputAttr(indiceT)
    .AddInputAttr(indiceT)
    .AddInputAttr(indiceT)
    .AddInputAttr(indiceT)
    .AddInputAttr(valueT)
    .AddOutputAttr(indiceT)
    .AddOutputAttr(indiceT)
    .AddOutputAttr(indiceT)
    .AddOutputAttr(indiceT)
    .AddOutputAttr(valueT);
}

void SetOutputShape(ShapeVector *dense_shape_shape, ShapeVector *batch_pointers_shape, ShapeVector *row_pointers_shape,
                    ShapeVector *col_indices_shape, ShapeVector *values_shape, int rank, int batch_size, int result_row,
                    int total_nnz) {
  dense_shape_shape->push_back(rank);
  batch_pointers_shape->push_back(batch_size + 1);
  row_pointers_shape->push_back(batch_size * (result_row + 1));
  col_indices_shape->push_back(total_nnz);
  values_shape->push_back(total_nnz);
}

template <typename valueT, typename indiceT>
void CopyResult(Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT> *results, indiceT *result_row_pointers,
                indiceT *result_col_indices, indiceT *result_batch_pointers, valueT *result_values, int batch_size,
                int result_row) {
  for (int i = 0; i < batch_size; i++) {
    const Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT> &output_matrix = results[i];
    const int64_t nnz = output_matrix.nonZeros();
    std::copy(output_matrix.outerIndexPtr(), output_matrix.outerIndexPtr() + result_row + 1,
              result_row_pointers + i * (result_row + 1));
    std::copy(output_matrix.innerIndexPtr(), output_matrix.innerIndexPtr() + nnz,
              result_col_indices + result_batch_pointers[i]);
    std::copy(output_matrix.valuePtr(), output_matrix.valuePtr() + nnz, result_values + result_batch_pointers[i]);
  }
}

template <typename indiceT>
void ComputeOutputShapeData(indiceT *output_shape_data, const int64_t rank, const int KRankWithBatch,
                            const int64_t batch_size, const indiceT result_row, const indiceT result_col) {
  const int KTwo = 2;
  const int KOne = 1;
  if (rank == KRankWithBatch) {
    *output_shape_data = batch_size;
    *(output_shape_data + KOne) = result_row;
    *(output_shape_data + KTwo) = result_col;
  } else {
    *output_shape_data = result_row;
    *(output_shape_data + KOne) = result_col;
  }
}
}  // namespace

void SparseMatrixSparseMatMulCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kInputsNum, kernel_name_);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kOutputsNum, kernel_name_);
  batch_size_ = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kInputIndex1)[0] - 1;
  indice_type_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputIndex0);
  value_type_ = AnfAlgo::GetInputDeviceDataType(kernel_node, kInputIndex4);
  transpose_a_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_A);
  transpose_b_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_B);
  adjoint_a_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, ADJOINT_A);
  adjoint_b_ = common::AnfAlgo::GetNodeAttr<bool>(kernel_node, ADJOINT_B);
  auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, kInputIndex0);
  rank_ = input_shape[0];
  node_wpt_ = kernel_node;

  auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "SparseMatrixSparseMatMul does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
  is_need_retrieve_output_shape_ = true;
}

template <typename indiceT, typename valueT>
void SparseMatrixSparseMatMulCpuKernelMod::Compute(const std::vector<kernel::AddressPtr> &inputs,
                                                   Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT> *results,
                                                   int64_t *results_nnz) {
  indiceT *batch_pointers_x1 = static_cast<indiceT *>(inputs[kInputIndex1]->addr);
  indiceT *batch_pointers_x2 = static_cast<indiceT *>(inputs[kInputIndex6]->addr);
  indiceT *row_pointers_x1 = static_cast<indiceT *>(inputs[kInputIndex2]->addr);
  indiceT *row_pointers_x2 = static_cast<indiceT *>(inputs[kInputIndex7]->addr);
  indiceT *col_indices_x1 = static_cast<indiceT *>(inputs[kInputIndex3]->addr);
  indiceT *col_indices_x2 = static_cast<indiceT *>(inputs[kInputIndex8]->addr);
  valueT *value_x1 = static_cast<valueT *>(inputs[kInputIndex4]->addr);
  valueT *value_x2 = static_cast<valueT *>(inputs[kInputIndex9]->addr);
  for (int64_t i = 0; i < batch_size_; i++) {
    int64_t nnz_x1 = batch_pointers_x1[i + 1] - batch_pointers_x1[i];
    int64_t nnz_x2 = batch_pointers_x2[i + 1] - batch_pointers_x2[i];
    indiceT *row_pointers_x1_batch_i = row_pointers_x1 + (x1_row_ + 1) * i;
    indiceT *row_pointers_x2_batch_i = row_pointers_x2 + (x2_row_ + 1) * i;
    indiceT *col_indices_x1_batch_i = col_indices_x1 + batch_pointers_x1[i];
    indiceT *col_indices_x2_batch_i = col_indices_x2 + batch_pointers_x2[i];
    valueT *value_x1_batch_i = value_x1 + batch_pointers_x1[i];
    valueT *value_x2_batch_i = value_x2 + batch_pointers_x2[i];
    auto x1_sparse_matrix =
      CreateEigenSparseMatrix<indiceT, valueT>(x1_row_, x1_col_, nnz_x1, row_pointers_x1_batch_i,
                                               col_indices_x1_batch_i, value_x1_batch_i, transpose_a_, adjoint_a_);
    auto x2_sparse_matrix =
      CreateEigenSparseMatrix<indiceT, valueT>(x2_row_, x2_col_, nnz_x2, row_pointers_x2_batch_i,
                                               col_indices_x2_batch_i, value_x2_batch_i, transpose_b_, adjoint_b_);
    results[i] = x1_sparse_matrix * x2_sparse_matrix;
    results_nnz[i + 1] = results[i].nonZeros();
  }
}

template <typename indiceT, typename valueT>
bool SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                        const std::vector<AddressPtr> &,
                                                        const std::vector<kernel::AddressPtr> &outputs) {
  CheckMatMul<indiceT>(inputs);
  std::vector<Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT>> results(batch_size_);
  Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT> *resultsPtr = results.data();
  std::vector<int64_t> results_nnz_vec(batch_size_ + 1, 0);  // store the nnz of each batch of the mul result
  int64_t *results_nnz = results_nnz_vec.data();
  Compute(inputs, resultsPtr, results_nnz);
  indiceT result_row = (transpose_a_ || adjoint_a_) ? x1_col_ : x1_row_;
  indiceT result_col = (transpose_b_ || adjoint_b_) ? x2_row_ : x2_col_;
  int64_t row_pointers_element_nums = (result_row + 1) * batch_size_;
  std::vector<indiceT> result_batch_pointers_vector(batch_size_ + 1);
  indiceT *result_batch_pointers = result_batch_pointers_vector.data();
  std::partial_sum(results_nnz, results_nnz + batch_size_ + 1, result_batch_pointers);
  indiceT total_nnz = result_batch_pointers[batch_size_];
  std::vector<indiceT> result_row_pointers_vector(row_pointers_element_nums);
  indiceT *result_row_pointers = result_row_pointers_vector.data();
  std::vector<valueT> result_values_vector(total_nnz + 1);
  valueT *result_values = result_values_vector.data();
  std::vector<indiceT> result_col_indices_vector(total_nnz + 1);
  indiceT *result_col_indices = result_col_indices_vector.data();
  CopyResult(resultsPtr, result_row_pointers, result_col_indices, result_batch_pointers, result_values, batch_size_,
             result_row);
  indiceT *output_shape_data = static_cast<indiceT *>(outputs[kOutputIndex0]->addr);
  const int KRankWithBatch = 3;
  ComputeOutputShapeData(output_shape_data, rank_, KRankWithBatch, batch_size_, result_row, result_col);
  indiceT *output_batch_data = static_cast<indiceT *>(outputs[kOutputIndex1]->addr);
  std::copy(result_batch_pointers, result_batch_pointers + batch_size_ + 1, output_batch_data);
  indiceT *output_row_data = static_cast<indiceT *>(outputs[kOutputIndex2]->addr);
  std::copy(result_row_pointers, result_row_pointers + row_pointers_element_nums, output_row_data);
  indiceT *output_col_data = static_cast<indiceT *>(outputs[kOutputIndex3]->addr);
  std::copy(result_col_indices, result_col_indices + total_nnz, output_col_data);
  valueT *output_values_data = static_cast<valueT *>(outputs[kOutputIndex4]->addr);
  std::copy(result_values, result_values + total_nnz, output_values_data);
  auto node_ = node_wpt_.lock();
  if (!node_) {
    MS_LOG(EXCEPTION) << "For SparseMatrixSparseMatMul, node_wpt_ is expired.";
  }
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(node_);
  std::vector<TypeId> dtypes(output_num);
  for (size_t i = 0; i < output_num; i++) {
    dtypes[i] = AnfAlgo::GetOutputDeviceDataType(node_, i);
  }
  ShapeVector dense_shape_shape, batch_pointers_shape, row_pointers_shape, col_indices_shape, values_shape;
  SetOutputShape(&dense_shape_shape, &batch_pointers_shape, &row_pointers_shape, &col_indices_shape, &values_shape,
                 rank_, batch_size_, result_row, total_nnz);
  common::AnfAlgo::SetOutputInferTypeAndShape(
    dtypes, {dense_shape_shape, batch_pointers_shape, row_pointers_shape, col_indices_shape, values_shape},
    node_.get());
  return true;
}

template <typename T>
bool SparseMatrixSparseMatMulCpuKernelMod::CheckMatMul(const std::vector<AddressPtr> &inputs) {
  int64_t x1_row = static_cast<T *>(inputs[kInputIndex0]->addr)[rank_ - 2];
  int64_t x1_col = static_cast<T *>(inputs[kInputIndex0]->addr)[rank_ - 1];
  int64_t x2_row = static_cast<T *>(inputs[kInputIndex5]->addr)[rank_ - 2];
  int64_t x2_col = static_cast<T *>(inputs[kInputIndex5]->addr)[rank_ - 1];

  // we store these values in private variable for future use
  x1_row_ = x1_row;
  x1_col_ = x1_col;
  x2_row_ = x2_row;
  x2_col_ = x2_col;

  if (transpose_a_ || adjoint_a_) {
    std::swap(x1_row, x1_col);
  }
  if (transpose_b_ || adjoint_b_) {
    std::swap(x2_row, x2_col);
  }
  if (x1_col != x2_row) {
    MS_EXCEPTION(ValueError) << "For SparseMatrixSparseMatMul, x1's col and x2's row must be the same, but got x1_col="
                             << x1_col << " and x2_row=" << x2_row << ".";
  }

  return true;
}

template <typename indiceT, typename valueT>
using SparseMatrixPtr = Eigen::Ref<const Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT>>;

template <typename indiceT, typename valueT>
SparseMatrixPtr<indiceT, valueT> SparseMatrixSparseMatMulCpuKernelMod::CreateEigenSparseMatrix(
  indiceT rows, indiceT cols, int64_t nnz, indiceT *row_pointers, indiceT *col_indices, valueT *values, bool transpose,
  bool adjoint) {
  Eigen::Map<const Eigen::SparseMatrix<valueT, Eigen::RowMajor, indiceT>> sparse_matrix(rows, cols, nnz, row_pointers,
                                                                                        col_indices, values);
  // The transpose/adjoint expressions are not actually evaluated until
  // necessary. Hence we don't create copies or modify the input matrix
  // inplace.
  if (transpose) {
    return sparse_matrix.transpose();
  }
  if (adjoint) {
    return sparse_matrix.adjoint();
  }
  return sparse_matrix;
}

std::vector<std::pair<KernelAttr, SparseMatrixSparseMatMulCpuKernelMod::SparseMatrixSparseMatMulFunc>>
  SparseMatrixSparseMatMulCpuKernelMod::func_list_ = {
    {ADD_KERNEL(kNumberTypeInt32, kNumberTypeFloat32),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int32_t, float>},
    {ADD_KERNEL(kNumberTypeInt32, kNumberTypeFloat64),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int32_t, double>},
    {ADD_KERNEL(kNumberTypeInt32, kNumberTypeComplex64),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int32_t, std::complex<float_t>>},
    {ADD_KERNEL(kNumberTypeInt32, kNumberTypeComplex128),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int32_t, std::complex<double_t>>},
    {ADD_KERNEL(kNumberTypeInt64, kNumberTypeFloat32),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int64_t, float>},
    {ADD_KERNEL(kNumberTypeInt64, kNumberTypeFloat64),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int64_t, double>},
    {ADD_KERNEL(kNumberTypeInt64, kNumberTypeComplex64),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int64_t, std::complex<float_t>>},
    {ADD_KERNEL(kNumberTypeInt64, kNumberTypeComplex128),
     &SparseMatrixSparseMatMulCpuKernelMod::LaunchKernel<int64_t, std::complex<double_t>>}};

std::vector<KernelAttr> SparseMatrixSparseMatMulCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, SparseMatrixSparseMatMulFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseMatrixSparseMatMul, SparseMatrixSparseMatMulCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore

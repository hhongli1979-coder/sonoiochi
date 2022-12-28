/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
#include "sparsefillemptyrows.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "kernel_log.h"
#include "status.h"

namespace {
const char* const kSparseFillEmptyRows = "SparseFillEmptyRows";
const uint32_t kOutputNum = 4;
const uint32_t kInputNum = 4;

#define SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DTYPE, TYPE)                       \
  case (DTYPE): {                                                             \
    ret = ComputeSparseFillEmptyRows<TYPE>(ctx, indices, values, dense_shape, \
                                           default_value);                    \
    break;                                                                    \
  }
}  // namespace

namespace aicpu {
template <typename T>
void SparseFillEmptyRowsCpuKernel::FillValue(
    const TTypes<int64_t>::Matrix& indices_matrix,
    std::vector<int64_t>& csr_offset,
    TTypes<int64_t>::Matrix& output_indices_matrix, const T* values_data,
    T* output_values_data, int64_t* reverse_index_map_data, const T default_value) {
  const int64_t N = indices_matrix.dimension(0);
  const int64_t rank = indices_matrix.dimension(1);
  const int64_t dense_rows = static_cast<int64_t>(csr_offset.size());
  std::vector<int64_t> filled_count(dense_rows, 0);
  // Fill in values for rows that are not missing
  for (int64_t i = 0; i < N; ++i) {
    const int64_t row = indices_matrix(i, 0);
    int64_t& offset = filled_count[row];
    // use filled_count to locate a specific offset position
    const int64_t output_i = ((row == 0) ? 0 : csr_offset[row - 1]) + offset;
    offset++;
    (void)std::copy_n(&indices_matrix(i, 0), rank,
                      &output_indices_matrix(output_i, 0));
    output_values_data[output_i] = values_data[i];
    reverse_index_map_data[i] = output_i;
  }

  // Fill in values for row that are missing
  for (int64_t row = 0; row < dense_rows; ++row) {
    const int64_t row_count = filled_count[row];
    if (row_count == 0) {  // empty row
      const int64_t starting_index = (row == 0) ? 0 : csr_offset[row - 1];
      output_indices_matrix(starting_index, 0) = row;
      for (int64_t col = 1; col < rank; ++col) {
        output_indices_matrix(starting_index, col) = 0;
      }
      output_values_data[starting_index] = default_value;
    }
  }
}

template <typename T>
KernelStatus SparseFillEmptyRowsCpuKernel::ComputeSparseFillEmptyRows(
    const CpuKernelContext& ctx, Tensor* indices, const Tensor* values,
    const Tensor* dense_shape, const Tensor* default_value_tensor) {
  const int kOutputIndicesOutput = 0;
  const int kOutputValuesOutput = 1;
  const int kEmptyRowIndicatorOutput = 2;
  const int kReverseIndexMapOutput = 3;

  Tensor* output_indices = ctx.Output(kOutputIndicesOutput);
  Tensor* output_values = ctx.Output(kOutputValuesOutput);
  Tensor* empty_row_indicator = ctx.Output(kEmptyRowIndicatorOutput);
  Tensor* reverse_index_map = ctx.Output(kReverseIndexMapOutput);

  T default_value = reinterpret_cast<T*>(default_value_tensor->GetData())[0];
  const int64_t N = indices->GetTensorShape()->GetDimSize(0);
  const int64_t dense_rows =
      reinterpret_cast<int64_t*>(dense_shape->GetData())[0];
  int64_t rank = indices->GetTensorShape()->GetDimSize(1);
  if (dense_rows == 0) {
    if (N != 0) {
      KERNEL_LOG_ERROR("dense_shape[0] = 0 but indices.shape[0] = %lld", N);
      return KERNEL_STATUS_PARAM_INVALID;
    }
    output_indices->GetTensorShape()->SetDimSizes({0, rank});
    output_values->GetTensorShape()->SetDimSizes({0});
    // Exit early
    return KERNEL_STATUS_OK;
  }

  bool rows_are_ordered = true;
  int64_t last_indices_row = 0;
  std::vector<int64_t> csr_offset(dense_rows, 0);

  // Construct EigenTensor to find elements easily
  EigenTensor indices_eigen(indices, indices->GetData());
  const auto indices_matrix = indices_eigen.matrix<int64_t>();
  T* values_data = reinterpret_cast<T*>(values->GetData());
  bool* empty_row_indicator_data =
      reinterpret_cast<bool*>(empty_row_indicator->GetData());
  int64_t* reverse_index_map_data =
      reinterpret_cast<int64_t*>(reverse_index_map->GetData());

  EigenTensor output_indices_eigen(output_indices, output_indices->GetData());
  auto output_indices_matrix = output_indices_eigen.matrix<int64_t>();
  T* output_values_data = reinterpret_cast<T*>(output_values->GetData());
  for (int64_t i = 0; i < N; ++i) {
    const int64_t row = indices_matrix(i, 0);
    if (row < 0 || row >= dense_rows) {
      KERNEL_LOG_ERROR("indices(%lld, 0) value is %lld which is invalid.", i,
                       row);
      return KERNEL_STATUS_PARAM_INVALID;
    }
    ++csr_offset[row];
    rows_are_ordered = rows_are_ordered && (row >= last_indices_row);
    last_indices_row = row;
  }

  bool all_rows_full = true;
  for (int64_t row = 0; row < dense_rows; ++row) {
    bool row_empty = (csr_offset[row] == 0);
    empty_row_indicator_data[row] = row_empty;
    all_rows_full = all_rows_full && !row_empty;
    // each row has at least one element
    csr_offset[row] = std::max(csr_offset[row], static_cast<int64_t>(1));
    if (row > 0) {
      csr_offset[row] += csr_offset[row - 1];
    }
  }
  if (all_rows_full && rows_are_ordered) {
    KERNEL_LOG_DEBUG(
        "all rows full and rows are ordered, N is %lld, dense_rows is %lld.", N,
        dense_rows);
    // Don't use the return value of std::copy_n
    (void)std::copy_n(&indices_matrix(0, 0), N * rank,
                      &output_indices_matrix(0, 0));
    (void)std::copy_n(values_data, N, output_values_data);
    for (int64_t i = 0; i < N; ++i) {
      reverse_index_map_data[i] = i;
    }
  } else {
    FillValue(indices_matrix, csr_offset, output_indices_matrix, values_data,
              output_values_data, reverse_index_map_data, default_value);
  }
  output_indices->GetTensorShape()->SetDimSizes(
      {csr_offset[dense_rows - 1], rank});
  output_values->GetTensorShape()->SetDimSizes({csr_offset[dense_rows - 1]});
  return KERNEL_STATUS_OK;
}

uint32_t SparseFillEmptyRowsCpuKernel::Compute(CpuKernelContext& ctx) {
  // nullptr check is required and other check does in verify func
  KERNEL_HANDLE_ERROR(
      NormalCheck(ctx, kInputNum, kOutputNum),
      "SparseFillEmptyRows check input and output number failed.");

  const int kIndicesInput = 0;
  const int kValuesInput = 1;
  const int kDenseShapeInput = 2;
  const int kDefaultVauleInput = 3;

  Tensor* indices = ctx.Input(kIndicesInput);
  Tensor* values = ctx.Input(kValuesInput);
  Tensor* dense_shape = ctx.Input(kDenseShapeInput);
  Tensor* default_value = ctx.Input(kDefaultVauleInput);

  DataType values_type = values->GetDataType();
  KernelStatus ret = KERNEL_STATUS_OK;

  switch (values_type) {
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_BOOL, bool)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_COMPLEX128, std::complex<double>)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_COMPLEX64, std::complex<float>)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_DOUBLE, double)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_FLOAT, float)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_FLOAT16, Eigen::half)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_INT16, int16_t)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_INT32, int32_t)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_INT64, int64_t)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_INT8, int8_t)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_UINT16, uint16_t)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_UINT32, uint32_t)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_UINT64, uint64_t)
    SPARSEFILLEMPTYROWS_DATA_TYPE_CASE(DT_UINT8, uint8_t)
    // Can't support DT_BF16 because DataType of cpu_types.h doesn't have this
    // type
    default:
      KERNEL_LOG_ERROR("SparseFillEmptyRows can't support this data type [%d].",
                       static_cast<int>(values_type));
      return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
  }
  if (ret != KERNEL_STATUS_OK) {
    KERNEL_LOG_ERROR("SparseFillEmptyRows compute failed.");
  }
  return static_cast<uint32_t>(ret);
}

REGISTER_CPU_KERNEL(kSparseFillEmptyRows, SparseFillEmptyRowsCpuKernel);
}  // namespace aicpu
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

#include "backend/kernel_compiler/cpu/matrix_diag_v3_cpu_kernel.h"
#include <algorithm>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include <utility>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatrixDiagV3InputsNum = 5;
constexpr size_t kMatrixDiagV3OutputsNum = 1;
bool align_superdiag = true;
bool align_subdiag = true;
int64_t num_batches = 0;
int32_t lower_diag_index = 0;
int32_t upper_diag_index = 0;
int32_t num_rows = -1;
int32_t num_cols = -1;
int64_t max_diag_len = 1;
int64_t diag_batch_base_index = 0;
int64_t diag_elements_in_batch = 0;
const size_t num2 = 2;
const size_t num3 = 3;
const size_t num4 = 4;
static std::pair<int64_t, int64_t> ComputeTwo(int64_t diag_index, int64_t max_diag_len, int32_t num_rows,
                                              int32_t num_cols, bool align_superdiag, bool align_subdiag) {
  int64_t zero = 0;
  bool left_align = (diag_index >= zero && align_superdiag) || (diag_index <= zero && align_subdiag);
  int64_t diag_len = std::min(num_rows + std::min(zero, diag_index), num_cols + std::min(zero, -diag_index));
  int64_t offset = (left_align) ? zero : (max_diag_len - diag_len);
  return {diag_len, offset};
}
}  // namespace

template <typename T>
void MatrixDiagV3CPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);

  if (AnfAlgo::HasNodeAttr("align", kernel_node)) {
    align = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "align");
    if (!(align == "" || align == "RIGHT_LEFT" || align == "RIGHT_RIGHT" || align == "LEFT_LEFT" ||
          align == "LEFT_RIGHT")) {
      MS_LOG(EXCEPTION) << "Attr 'align' of 'MatrixDiagPartV3' is not in: 'LEFT_RIGHT', "
                           "'RIGHT_LEFT', 'LEFT_LEFT', 'RIGHT_RIGHT'.";
    }
    if (align == "") align = "RIGHT_LEFT";
  } else {
    align = "RIGHT_LEFT";
  }

  diagonal_data_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto padding_type = AnfAlgo::GetInputDeviceDataType(kernel_node, num4);
  auto output_data_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);

  if (diagonal_data_type != padding_type) {
    MS_LOG(EXCEPTION) << "The data type of input(x) need be same with input(padding_value).";
  }

  if (diagonal_data_type != output_data_type) {
    MS_LOG(EXCEPTION) << "The data type of input(x) need be same with output.";
  }

  diagonal_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  k_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  size_t k_dim_size = k_shape.size();
  if (k_dim_size > num2) {
    MS_LOG(EXCEPTION) << "k_dim_size must <= 2, received " << k_dim_size << ".";
  }
}

template <typename T>
bool MatrixDiagV3CPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                      const std::vector<kernel::AddressPtr> &workspace,
                                      const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatrixDiagV3InputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatrixDiagV3OutputsNum, kernel_name_);
  MS_EXCEPTION_IF_NULL(inputs[0]);     // x
  MS_EXCEPTION_IF_NULL(inputs[1]);     // k
  MS_EXCEPTION_IF_NULL(inputs[num2]);  // num_rows
  MS_EXCEPTION_IF_NULL(inputs[num3]);  // num_cols
  MS_EXCEPTION_IF_NULL(inputs[num4]);  // padding_value
  MS_EXCEPTION_IF_NULL(outputs[0]);    // output
  lower_diag_index = 0;
  upper_diag_index = 0;
  num_rows = -1;
  num_cols = -1;
  const size_t diag_rank = diagonal_shape.size();
  if (diag_rank < 1) {
    MS_LOG(EXCEPTION) << "input x dims must >=1 while got " << diag_rank << ".";
    return false;
  }
  max_diag_len = SizeToLong(diagonal_shape[diag_rank - 1]);
  // k
  auto *k_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(k_data);
  lower_diag_index = k_data[0];
  upper_diag_index = lower_diag_index;
  size_t k_num = static_cast<size_t>(inputs[1]->size / sizeof(int32_t));
  if (k_num == 0 || k_num > num2) {
    MS_LOG(EXCEPTION) << "k must have only one or two elements, received " << k_num << "elements.";
    return false;
  }
  if (k_num == num2) {
    upper_diag_index = k_data[1];
  }
  if (!(lower_diag_index <= upper_diag_index)) {
    MS_LOG(EXCEPTION) << "lower_diag_index must be smaller than upper_diag_index,received " << lower_diag_index
                      << " is larger than " << upper_diag_index;
  }
  const int64_t num_diags = upper_diag_index - lower_diag_index + 1;
  // num_rows
  size_t num_rows_num = static_cast<size_t>(inputs[num2]->size / sizeof(int32_t));
  if (!(num_rows_num == 1)) {
    MS_LOG(EXCEPTION) << "num_rows must have only one element, received " << num_rows_num << " elements. ";
  }
  auto *num_rows_data = reinterpret_cast<int32_t *>(inputs[num2]->addr);
  MS_EXCEPTION_IF_NULL(num_rows_data);
  num_rows = num_rows_data[0];
  // num_cols
  size_t num_cols_num = static_cast<size_t>(inputs[num3]->size / sizeof(int32_t));
  if (!(num_cols_num == 1)) {
    MS_LOG(EXCEPTION) << "num_cols must have only one element, received " << num_cols_num << " elements. ";
  }
  auto *num_cols_data = reinterpret_cast<int32_t *>(inputs[num3]->addr);
  MS_EXCEPTION_IF_NULL(num_cols_data);
  num_cols = num_cols_data[0];

  const int32_t min_rows = max_diag_len + std::max(-upper_diag_index, 0);
  const int32_t min_cols = max_diag_len + std::max(lower_diag_index, 0);
  if (num_rows != -1 && num_rows < min_rows) {
    MS_LOG(EXCEPTION) << "The number of rows is too small.";
    return false;
  }
  if (num_cols != -1 && num_cols < min_cols) {
    MS_LOG(EXCEPTION) << "The number of columns is too small.";
    return false;
  }
  if (num_rows == -1 && num_cols == -1) {
    num_rows = std::max(min_rows, min_cols);
    num_cols = num_rows;
  }
  if (num_rows == -1) {
    num_rows = min_rows;
  }
  if (num_cols == -1) {
    num_cols = min_cols;
  }
  if (num_rows != min_rows && num_cols != min_cols) {
    MS_LOG(EXCEPTION) << "The number of rows or columns is not consistent with "
                         "the specified d_lower, d_upper, and diagonal.";
    return false;
  }
  diag_elements_in_batch = num_diags * max_diag_len;
  diag_batch_base_index = 0 * diag_elements_in_batch;
  size_t num_element = static_cast<size_t>(outputs[0]->size / sizeof(T));
  num_batches = (SizeToLong(num_element)) / (num_rows * num_cols);

  return MatrixDiagV3CPUKernel<T>::DoLaunch(inputs, outputs);
}

template <typename T>
bool MatrixDiagV3CPUKernel<T>::DoLaunch(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> &outputs) {
  align_superdiag = align == "LEFT_LEFT" || align == "LEFT_RIGHT";
  align_subdiag = align == "LEFT_LEFT" || align == "RIGHT_LEFT";
  // padding_value
  size_t padding_value_num = static_cast<size_t>(inputs[num4]->size / sizeof(T));
  if (!(padding_value_num == 1)) {
    MS_LOG(EXCEPTION) << "padding_value must have only one element, received " << padding_value_num << " elements. ";
  }
  auto *padding_value_data = reinterpret_cast<T *>(inputs[num4]->addr);
  MS_EXCEPTION_IF_NULL(padding_value_data);
  T padding_value = padding_value_data[0];

  auto *diagonal_data = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(diagonal_data);
  auto *output_data = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_data);
  int64_t elem = 0;
  for (int64_t index_array = 0; index_array < num_batches; index_array++) {
    for (int64_t i = 0; i < num_rows; i++) {
      for (int64_t j = 0; j < num_cols; j++) {
        int64_t diag_index = j - i;
        int64_t diag_index_in_input = upper_diag_index - diag_index;
        int64_t diag_len, offset;
        std::tie(diag_len, offset) =
          ComputeTwo(diag_index, max_diag_len, num_rows, num_cols, align_superdiag, align_subdiag);
        int64_t index_in_the_diagonal = j - std::max<int64_t>(diag_index, 0) + offset;
        if (lower_diag_index <= diag_index && diag_index <= upper_diag_index) {
          output_data[elem] =
            diagonal_data[diag_batch_base_index + diag_index_in_input * max_diag_len + index_in_the_diagonal];
          elem++;
        } else {
          output_data[elem] = padding_value;
          elem++;
        }
      }
    }
    diag_batch_base_index += diag_elements_in_batch;
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore

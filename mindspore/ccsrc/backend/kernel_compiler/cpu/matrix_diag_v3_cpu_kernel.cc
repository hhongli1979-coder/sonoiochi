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
#include<string>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatrixDiagV3InputsNum = 5;
constexpr size_t kMatrixDiagV3OutputsNum = 1;
bool left_align_superdiagonal = true;
bool left_align_subdiagonal = true;
const char *MATRIX_DIAG_V3 = "MatrixDiagV3";

#define MATRIXDIAGV3_COMPUTE_CASE(DTYPE, TYPE, inputs, outputs) \
  case (DTYPE): {                                               \
    bool result = DoLaunch<TYPE>(inputs, outputs);              \
    if (result != true) {                                       \
      MS_LOG(EXCEPTION) <<"MatrixDiagV3 kernel compute failed.";\
      return result;                                            \
    }                                                           \
    break;                                                      \
  }
}  // namespace

template <typename T>
void MatrixDiagV3CPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  diagonal_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  k_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  num_rows_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
  num_cols_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 3);
  padding_value_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 4);

  auto align = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "align");
  if(!(align == "" || align == "RIGHT_LEFT" || align == "RIGHT_RIGHT" ||
		align == "LEFT_LEFT" || align == "LEFT_RIGHT")){
    MS_LOG(EXCEPTION) <<"Attr 'align' of 'MatrixDiagV3' is not in: 'LEFT_RIGHT', "
	                    "'RIGHT_LEFT', 'LEFT_LEFT', 'RIGHT_RIGHT'.";
  }

  auto diagonal_data_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto padding_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 4);
  auto output_data_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);

  if(diagonal_data_type != padding_type){
    MS_LOG(EXCEPTION) <<"The data type of input(x) need be same with input(padding_value).";
  }

  if(diagonal_data_type != output_data_type){
    MS_LOG(EXCEPTION) <<"The data type of input(x) need be same with output.";
  }
}

template <typename T>
bool MatrixDiagV3CPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
const std::vector<kernel::AddressPtr> &workspace, const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatrixDiagV3InputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatrixDiagV3OutputsNum, kernel_name_);

  auto data_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  switch (data_type) {
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeInt8, int8_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeInt16, int16_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeInt32, int32_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeInt64, int64_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeUInt8, uint8_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeUInt16, uint16_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeUInt32, uint32_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeUInt64, uint64_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeFloat16, Eigen::half, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeFloat32, std::float_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeFloat64, std::double_t, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeComplex64, std::complex<std::float_t>, inputs, outputs)
	MATRIXDIAGV3_COMPUTE_CASE(kNumberTypeComplex128, std::complex<std::double_t>, inputs, outputs)

	default:
	    MS_LOG(EXCEPTION) <<"MatrixDiagV3 kernel data type not support.";
		return false;
  }
  return true;
}

template <typename T>
std::pair<int, int> MatrixDiagV3CPUKernel<T>::ComputeDiagLenAndContentOffset(
  int diag_index, int max_diag_len, int num_rows, int num_cols,
  bool left_align_superdiagonal, bool left_align_subdiagonal) {
  const bool left_align = (diag_index >= 0 && left_align_superdiagonal) ||
	(diag_index <= 0 && left_align_subdiagonal);
  const int diag_len = std::min(num_rows + std::min(0, diag_index),
	num_cols - std::max(0, diag_index));
  const int content_offset = (left_align) ? 0 : (max_diag_len - diag_len);
  return { diag_len, content_offset };
}

template <typename T>
bool MatrixDiagV3CPUKernel<T>::DoLaunch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs) {
  int32_t lower_diag_index = 0;
  int32_t upper_diag_index = 0;
  int32_t num_rows = -1;
  int32_t num_cols = -1;

  auto *k_data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  lower_diag_index = k_data[0];
  upper_diag_index = lower_diag_index;
  int64_t k_num = inputs[1]->size / sizeof(int32_t);
  if (k_num <= 0 || k_num > 2) {
    MS_LOG(EXCEPTION) <<"k must have only one or two elements, received "<<k_num<<"elements.";
	return false;
  }
  else if (k_num == 2) {
	upper_diag_index = k_data[1];
  }
  if(!(lower_diag_index <= upper_diag_index)){
    MS_LOG(EXCEPTION) <<"lower_diag_index must be smaller than upper_diag_index,received "
                      <<lower_diag_index<<" is larger than "<<upper_diag_index;
  }

  // num_rows
  int64_t num_rows_num = inputs[2]->size / sizeof(int32_t);
  if(!(num_rows_num == 1)){
    MS_LOG(EXCEPTION) <<"num_rows must have only one element, received "<< num_rows_num<<" elements. ";
  }
  auto *num_rows_data = reinterpret_cast<int32_t *>(inputs[2]->addr);
  num_rows = num_rows_data[0];

  // num_cols
  int64_t num_cols_num = inputs[3]->size / sizeof(int32_t);
  if(!(num_cols_num == 1)){
    MS_LOG(EXCEPTION) <<"num_cols must have only one element, received "<< num_cols_num<<" elements. ";
  }
  auto *num_cols_data = reinterpret_cast<int32_t *>(inputs[3]->addr);
  num_cols = num_cols_data[0];

  // padding_value
  int64_t padding_value_num = inputs[3]->size / sizeof(T);
  if(!(padding_value_num == 1)){
    MS_LOG(EXCEPTION) <<"padding_value must have only one element, received "<< padding_value_num<<" elements. ";
  }
  auto *padding_value_data = reinterpret_cast<T *>(inputs[4]->addr);
  T padding_value = padding_value_data[0];

  const int32_t diag_rank = diagonal_shape.size(); //Tensor的shape的总维度数
  const int64_t num_diags = upper_diag_index - lower_diag_index + 1; //对角线条数
  const int64_t max_diag_len = diagonal_shape[diag_rank - 1];
  const int32_t min_num_rows = max_diag_len - std::min(upper_diag_index, 0);
  const int32_t min_num_cols = max_diag_len + std::max(lower_diag_index, 0);
  if (num_rows != -1 && num_rows < min_num_rows) {
    MS_LOG(EXCEPTION) <<"The number of rows is too small.";
	return false;
  }
  if (num_cols != -1 && num_cols < min_num_cols) {
    MS_LOG(EXCEPTION) <<"The number of columns is too small.";
	return false;
  }

  // If both num_rows and num_cols are unknown, assume that output is square.
  // Otherwise, use smallest possible values.
  if (num_rows == -1 && num_cols == -1) {
	num_rows = std::max(min_num_rows, min_num_cols);
	num_cols = num_rows;
  }
  else if (num_rows == -1) {
	num_rows = min_num_rows;
  }
  else if (num_cols == -1) {
	num_cols = min_num_cols;
  }
  if (num_rows != min_num_rows && num_cols != min_num_cols) {
    MS_LOG(EXCEPTION) <<"The number of rows or columns is not consistent with "
		"the specified d_lower, d_upper, and diagonal.";
	return false;
  }

  auto align = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "align");
  left_align_superdiagonal = align == "LEFT_LEFT" || align == "LEFT_RIGHT";
  left_align_subdiagonal = align == "LEFT_LEFT" || align == "RIGHT_LEFT";

  auto *diagonal_data = reinterpret_cast<T *>(inputs[0]->addr);
  uint64_t diagonal_num_element = inputs[0]->size / sizeof(T);
  auto *output_data = reinterpret_cast<T *>(outputs[0]->addr);
  int64_t diag_elements_in_batch = num_diags * max_diag_len;
  int64_t diag_batch_base_index = 0 * diag_elements_in_batch;
  uint64_t num_element = outputs[0]->size / sizeof(T);
  uint64_t num_batches = num_element / (num_rows*num_cols);
  int64_t elem = 0;

  for (int64_t batch = 0; batch < num_batches ; ++batch) {
	  for (int64_t i = 0; i < num_rows; ++i) {
		  for (int64_t j = 0; j < num_cols; ++j) {
			  const int diag_index = j - i;
			  const int diag_index_in_input = upper_diag_index - diag_index;
			  int diag_len, content_offset;
			  std::tie(diag_len, content_offset) = ComputeDiagLenAndContentOffset(
				  diag_index, max_diag_len, num_rows, num_cols,
				  left_align_superdiagonal, left_align_subdiagonal);
			  const int index_in_the_diagonal =
				  j - std::max<int64_t>(diag_index, 0) + content_offset;
			  if (lower_diag_index <= diag_index &&
				  diag_index <= upper_diag_index) {
				  output_data[elem] = diagonal_data[diag_batch_base_index +
					  diag_index_in_input * max_diag_len +
					  index_in_the_diagonal];
				  elem++;
			  }
			  else {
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

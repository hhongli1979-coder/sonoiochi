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

#include "backend/kernel_compiler/cpu/matrix_diag_part_v3_cpu_kernel.h"
#include <algorithm>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include <tuple>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatrixDiagPartV3InputsNum = 3;
constexpr size_t kMatrixDiagPartV3OutputsNum = 1;

static std::pair<int64_t, int64_t> ComputeDiagLenAndContentOffset(
    int64_t diag_index, int64_t max_diag_len, int64_t num_rows,
    int64_t num_cols, bool left_align_superdiagonal,
    bool left_align_subdiagonal) {
  int64_t zero = 0;
  const bool left_align = (diag_index >= 0 && left_align_superdiagonal) ||
                          (diag_index <= 0 && left_align_subdiagonal);
  const int diag_len = std::min(num_rows + std::min(zero, diag_index),
                                num_cols - std::max(zero, diag_index));
  const int64_t content_offset = (left_align) ? 0 : (max_diag_len - diag_len);
  return {diag_len, content_offset};
}
}  // namespace

template <typename T>
void MatrixDiagPartV3CPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);

  if (AnfAlgo::HasNodeAttr("align", kernel_node)) {
    align = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "align");
    if(!(align == "" || align == "RIGHT_LEFT" || align == "RIGHT_RIGHT" ||
		 align == "LEFT_LEFT" || align == "LEFT_RIGHT")){
      MS_LOG(EXCEPTION) <<"Attr 'align' of 'MatrixDiagPartV3' is not in: 'LEFT_RIGHT', "
	                      "'RIGHT_LEFT', 'LEFT_LEFT', 'RIGHT_RIGHT'.";
    }
    if (align == "") align = "RIGHT_LEFT";
  } else{
    align = "RIGHT_LEFT";
  }

  auto padding_data_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 2);
  input_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto output_data_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);

  if(padding_data_type != input_dtype){
    MS_LOG(EXCEPTION) <<"The data type of input(x) need be same with input(padding_value).";
  }

  if(input_dtype != output_data_type){
    MS_LOG(EXCEPTION) <<"The data type of input(x) need be same with output.";
  }

  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  k_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  size_t k_dim_size = k_shape.size();
  if (k_dim_size > 2) {
    MS_LOG(EXCEPTION) <<"k_dim_size must <= 2, received "<<k_dim_size<<".";
  }
}

template <typename T>
bool MatrixDiagPartV3CPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
const std::vector<kernel::AddressPtr> &workspace, const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatrixDiagPartV3InputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatrixDiagPartV3OutputsNum, kernel_name_);

  switch (input_dtype) {
    case kNumberTypeInt8:
    case kNumberTypeInt16:
    case kNumberTypeInt32:
    case kNumberTypeInt64:
    case kNumberTypeUInt8:
    case kNumberTypeUInt16:
    case kNumberTypeUInt32:
    case kNumberTypeUInt64:
    case kNumberTypeFloat64:
    case kNumberTypeFloat32:
    case kNumberTypeFloat16:
      break;
    default:
      MS_LOG(EXCEPTION) <<"MatrixDiagPartV3 kernel data type not support.";
      return false;
  }
  return MatrixDiagPartV3CPUKernel<T>::DoLaunch(inputs, outputs);
}


template <typename T>
bool MatrixDiagPartV3CPUKernel<T>::DoLaunch(const std::vector<kernel::AddressPtr> &inputs,
const std::vector<kernel::AddressPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(inputs[0]);  // x
  MS_EXCEPTION_IF_NULL(inputs[1]);  // k
  MS_EXCEPTION_IF_NULL(inputs[2]);   // padding_value
  MS_EXCEPTION_IF_NULL(outputs[0]); // output

  // k
  int64_t lower_diag_index = 0;
  int64_t upper_diag_index = 0;
  const int64_t zero = 0;
  size_t k_len = static_cast<size_t>(inputs[1]->size / sizeof(int32_t));
  auto k_Data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(k_Data);
  if (k_len <= 0 || k_len > 2) {
    MS_LOG(EXCEPTION) <<"k must have only one or two elements, received "<<k_len<<"elements.";
	return false;
  }
  lower_diag_index = k_Data[0];
  upper_diag_index = k_Data[0];
  if (k_len == 2){
    upper_diag_index = k_Data[1];
  }
  if(!(lower_diag_index <= upper_diag_index)){
    MS_LOG(EXCEPTION) <<" k[0] must not be larger than k[1] . ,received "
                      <<lower_diag_index<<" is larger than "<<upper_diag_index;
  }

  // x
  size_t input_dims = x_shape.size();
  if (input_dims < 2) {
    MS_LOG(EXCEPTION) <<"input x dims must >=2 while got "<<input_dims<<".";
	return false;
  }
  int64_t num_cols = SizeToLong(x_shape[input_dims - 1]);
  int64_t num_rows = SizeToLong(x_shape[input_dims - 2]);
  auto input_data = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_data);
  size_t input_numelements = static_cast<size_t>(inputs[0]->size / sizeof(T));
  int64_t num_array = (SizeToLong(input_numelements)) / (num_rows * num_cols);

  bool left_align_superdiagonal = true;
  bool left_align_subdiagonal = true;
  if (align == "LEFT_LEFT" || align == "LEFT_RIGHT")
    left_align_superdiagonal = true;
  else
    left_align_superdiagonal = false;
  if (align == "LEFT_LEFT" || align == "RIGHT_LEFT")
    left_align_subdiagonal = true;
  else
    left_align_subdiagonal = false;

  int64_t num_diags = upper_diag_index - lower_diag_index + 1;
  int64_t max_diag_len = std::min(num_rows + std::min(upper_diag_index, zero),
                                  num_cols - std::max(lower_diag_index, zero));

  // padding_value
  size_t padding_value_num = static_cast<size_t>(inputs[2]->size / sizeof(T));
  if(!(padding_value_num == 1)){
    MS_LOG(EXCEPTION) <<"padding_value must have only one element, received "<< padding_value_num<<" elements. ";
  }
  auto *padding_value_data = reinterpret_cast<T *>(inputs[2]->addr);
  MS_EXCEPTION_IF_NULL(padding_value_data);
  T padding_value = padding_value_data[0];

  auto output_data = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_data);

  const int64_t output_elements_in_batch = num_diags * max_diag_len;
  const int64_t data_num = num_array * max_diag_len;
  size_t Num_array = IntToSize(num_array);

  const int64_t kParallelArrayNumSameShape = 2048;  // 2048个array就用所有核跑
  if (data_num >= kParallelArrayNumSameShape) {
    auto task = [&output_data, &input_data, padding_value, output_elements_in_batch, num_diags, upper_diag_index,
                 zero, max_diag_len, num_rows, num_cols, left_align_superdiagonal, left_align_subdiagonal]
                 (size_t start, size_t end) {
      int64_t output_base_index = start * output_elements_in_batch;
      for (size_t batch = start; batch < end; ++batch)
        for (int64_t m = 0; m < num_diags; ++m) {
          int64_t content_offset = 0;
          int64_t diag_len = 0;
          int64_t diag_index = upper_diag_index - m;
          int64_t y_offset = std::max(zero, -diag_index);
          int64_t x_offset = std::max(zero, diag_index);
          std::tie(diag_len, content_offset) = ComputeDiagLenAndContentOffset(
              diag_index, max_diag_len, num_rows, num_cols,
              left_align_superdiagonal, left_align_subdiagonal);
          // Fills the diagonal.
          for (int64_t n = 0; n < max_diag_len; n++)
            output_data[output_base_index + content_offset + n] =
                input_data[batch * num_rows * num_cols +
                          (n + y_offset) * num_cols + n + x_offset];
          // Padding.
          const bool left_align = (content_offset == 0);
          const int64_t padding_start = (left_align) ? diag_len : 0;
          const int64_t padding_end =
              (left_align) ? max_diag_len : content_offset;
          int64_t n = padding_start;
          while (n < padding_end) {
            output_data[output_base_index + n] = padding_value;
            n += 1;
          }
          output_base_index += max_diag_len;
        }
    };
    CPUKernelUtils::ParallelFor(task, Num_array);
  }
  else {
    //若数据量小，不进行分片，使用单AI CPU核进行计算。
    int64_t output_base_index = 0;
    for (int64_t batch = 0; batch < num_array; ++batch)
      for (int64_t m = 0; m < num_diags; ++m) {
        int64_t content_offset = 0;
        int64_t diag_len = 0;
        int64_t diag_index = upper_diag_index - m;
        int64_t y_offset = std::max(zero, -diag_index);
        int64_t x_offset = std::max(zero, diag_index);
        std::tie(diag_len, content_offset) = ComputeDiagLenAndContentOffset(
            diag_index, max_diag_len, num_rows, num_cols,
            left_align_superdiagonal, left_align_subdiagonal);
        // Fills the diagonal.
        for (int64_t n = 0; n < max_diag_len; n++)
          output_data[output_base_index + content_offset + n] =
              input_data[batch * num_rows * num_cols +
                        (n + y_offset) * num_cols + n + x_offset];
        // Padding.
        const bool left_align = (content_offset == 0);
        const int64_t padding_start = (left_align) ? diag_len : 0;
        const int64_t padding_end =
            (left_align) ? max_diag_len : content_offset;
        int64_t n = padding_start;
        while (n < padding_end) {
          output_data[output_base_index + n] = padding_value;
          n += 1;
        }
        output_base_index += max_diag_len;
      }
  }
  return true;
}

}  // namespace kernel
}  // namespace mindspore

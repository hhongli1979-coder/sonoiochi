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
#include <utility>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatrixDiagPartV3InputsNum = 3;
constexpr size_t kMatrixDiagPartV3OutputsNum = 1;
int64_t data_num = 0;
int64_t num_array = 0;
const size_t num2 = 2;
static std::pair<int64_t, int64_t> ComputeTwo(int64_t diag_index, int64_t max_diag_len, int64_t num_rows,
                                              int64_t num_cols, bool align_superdiag, bool align_subdiag) {
  int64_t zero1 = 0;
  bool left_align = (diag_index >= zero1 && align_superdiag) || (diag_index <= zero1 && align_subdiag);
  int64_t diag_len = std::min(num_rows + std::min(zero1, diag_index), num_cols + std::min(zero1, -diag_index));
  int64_t offset = (left_align) ? zero1 : (max_diag_len - diag_len);
  return {diag_len, offset};
}
}  // namespace

template <typename T>
void MatrixDiagPartV3CPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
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

  auto padding_data_type = AnfAlgo::GetInputDeviceDataType(kernel_node, num2);
  input_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto output_data_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);

  if (padding_data_type != input_dtype) {
    MS_LOG(EXCEPTION) << "The data type of input(x) need be same with input(padding_value).";
  }

  if (input_dtype != output_data_type) {
    MS_LOG(EXCEPTION) << "The data type of input(x) need be same with output.";
  }

  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  k_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  size_t k_dim_size = k_shape.size();
  if (k_dim_size > num2) {
    MS_LOG(EXCEPTION) << "k_dim_size must <= 2, received " << k_dim_size << ".";
  }
}

template <typename T>
bool MatrixDiagPartV3CPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                          const std::vector<kernel::AddressPtr> &workspace,
                                          const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatrixDiagPartV3InputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatrixDiagPartV3OutputsNum, kernel_name_);
  MS_EXCEPTION_IF_NULL(inputs[0]);     // x
  MS_EXCEPTION_IF_NULL(inputs[1]);     // k
  MS_EXCEPTION_IF_NULL(inputs[num2]);  // padding_value
  MS_EXCEPTION_IF_NULL(outputs[0]);    // output
  // k
  int64_t lower_diag_index = 0;
  upper_diag_index = 0;
  size_t k_len = static_cast<size_t>(inputs[1]->size / sizeof(int32_t));
  auto k_Data = reinterpret_cast<int32_t *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(k_Data);
  if (k_len == 0 || k_len > num2) {
    MS_LOG(EXCEPTION) << "k must have only one or two elements, received " << k_len << "elements.";
    return false;
  }
  lower_diag_index = k_Data[0];
  upper_diag_index = k_Data[0];
  if (k_len == num2) {
    upper_diag_index = k_Data[1];
  }
  if (!(lower_diag_index <= upper_diag_index)) {
    MS_LOG(EXCEPTION) << " k[0] must not be larger than k[1] . ,received " << lower_diag_index << " is larger than "
                      << upper_diag_index;
  }
  // x
  size_t input_dims = x_shape.size();
  if (input_dims < num2) {
    MS_LOG(EXCEPTION) << "input x dims must >=2 while got " << input_dims << ".";
    return false;
  }
  num_cols = SizeToLong(x_shape[input_dims - 1]);
  num_rows = SizeToLong(x_shape[input_dims - num2]);
  size_t input_numelements = static_cast<size_t>(inputs[0]->size / sizeof(T));
  num_array = (SizeToLong(input_numelements)) / (num_rows * num_cols);

  if (align == "LEFT_LEFT" || align == "LEFT_RIGHT")
    align_superdiag = true;
  else
    align_superdiag = false;
  if (align == "LEFT_LEFT" || align == "RIGHT_LEFT")
    align_subdiag = true;
  else
    align_subdiag = false;

  num_diags = upper_diag_index - lower_diag_index + 1;
  max_diag_len = std::min(num_rows + std::min(upper_diag_index, zero), num_cols - std::max(lower_diag_index, zero));
  output_elements_in_batch = num_diags * max_diag_len;
  data_num = num_array * max_diag_len;
  return MatrixDiagPartV3CPUKernel<T>::DoLaunch(inputs, outputs);
}

template <typename T>
bool MatrixDiagPartV3CPUKernel<T>::DoLaunch(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  // padding_value
  size_t padding_value_num = static_cast<size_t>(inputs[num2]->size / sizeof(T));
  if (!(padding_value_num == 1)) {
    MS_LOG(EXCEPTION) << "padding_value must have only one element, received " << padding_value_num << " elements. ";
  }
  auto *padding_value_data = reinterpret_cast<T *>(inputs[num2]->addr);
  MS_EXCEPTION_IF_NULL(padding_value_data);
  T padding_value = padding_value_data[0];
  auto output_data = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_data);
  auto input_data = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_data);
  size_t Num_array = IntToSize(num_array);

  const int64_t kParallelArrayNumSameShape = 2048;  // 数据量大就用所有核跑
  if (data_num >= kParallelArrayNumSameShape) {
    auto task = [this, &output_data, &input_data, padding_value](size_t start, size_t end) {
      int64_t out_begin_index = start * output_elements_in_batch;
      for (size_t index_array = start; index_array < end; index_array++)
        for (int64_t i = 0; i < num_diags; i++) {
          int64_t offset = 0;
          int64_t diag_len = 0;
          int64_t diag_index = upper_diag_index - i;
          int64_t col_offset = std::max(zero, -diag_index);
          int64_t row_offset = std::max(zero, diag_index);
          std::tie(diag_len, offset) =
            ComputeTwo(diag_index, max_diag_len, num_rows, num_cols, align_superdiag, align_subdiag);

          for (int64_t n = 0; n < max_diag_len; n++)
            output_data[out_begin_index + offset + n] =
              input_data[index_array * num_rows * num_cols + (n + col_offset) * num_cols + n + row_offset];

          const bool left_align = (offset == 0);
          const int64_t padding_start = (left_align) ? diag_len : 0;
          const int64_t padding_end = (left_align) ? max_diag_len : offset;
          int64_t n = padding_start;
          while (n < padding_end) {
            output_data[out_begin_index + n] = padding_value;
            n += 1;
          }
          out_begin_index += max_diag_len;
        }
    };
    CPUKernelUtils::ParallelFor(task, Num_array);
  } else {
    // 若数据量小，不进行分片，使用单AI CPU核进行计算。
    int64_t out_begin_index = 0;
    for (int64_t index_array = 0; index_array < num_array; index_array++)
      for (int64_t i = 0; i < num_diags; i++) {
        int64_t offset = 0;
        int64_t diag_len = 0;
        int64_t diag_index = upper_diag_index - i;
        int64_t col_offset = std::max(zero, -diag_index);
        int64_t row_offset = std::max(zero, diag_index);
        std::tie(diag_len, offset) =
          ComputeTwo(diag_index, max_diag_len, num_rows, num_cols, align_superdiag, align_subdiag);

        for (int64_t n = 0; n < max_diag_len; n++)
          output_data[out_begin_index + offset + n] =
            input_data[index_array * num_rows * num_cols + (n + col_offset) * num_cols + n + row_offset];

        const bool left_align = (offset == 0);
        const int64_t padding_start = (left_align) ? diag_len : 0;
        const int64_t padding_end = (left_align) ? max_diag_len : offset;
        int64_t n = padding_start;
        while (n < padding_end) {
          output_data[out_begin_index + n] = padding_value;
          n += 1;
        }
        out_begin_index += max_diag_len;
      }
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore

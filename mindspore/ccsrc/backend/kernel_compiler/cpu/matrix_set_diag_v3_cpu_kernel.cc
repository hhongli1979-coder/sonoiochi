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

#include "backend/kernel_compiler/cpu/matrix_set_diag_v3_cpu_kernel.h"
#include <algorithm>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatrixSetDiagV3InputsNum = 3;
constexpr size_t kMatrixSetDiagV3OutputsNum = 1;
size_t input_numelements = 0;
const size_t num2 = 2;
const size_t kParallelDataNum = 64 * 1024;
}  // namespace

template <typename T>
void MatrixSetDiagV3CPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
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

  auto diagonal_data_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  input_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto output_data_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);

  if (diagonal_data_type != input_dtype) {
    MS_LOG(EXCEPTION) << "The data type of input(x) need be same with input(diagonal).";
  }

  if (input_dtype != output_data_type) {
    MS_LOG(EXCEPTION) << "The data type of input(x) need be same with output.";
  }

  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  diagonal_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  k_shape = AnfAlgo::GetInputDeviceShape(kernel_node, num2);
  size_t k_dim_size = k_shape.size();
  if (k_dim_size > num2) {
    MS_LOG(EXCEPTION) << "k_dim_size must <= 2, received " << k_dim_size << ".";
  }
}

template <typename T>
bool MatrixSetDiagV3CPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
                                         const std::vector<kernel::AddressPtr> &workspace,
                                         const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatrixSetDiagV3InputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatrixSetDiagV3OutputsNum, kernel_name_);
  MS_EXCEPTION_IF_NULL(inputs[0]);     // x
  MS_EXCEPTION_IF_NULL(inputs[1]);     // diagonal
  MS_EXCEPTION_IF_NULL(inputs[num2]);  // k
  MS_EXCEPTION_IF_NULL(outputs[0]);    // output
  size_t input_dims = x_shape.size();
  if (input_dims < num2) {
    MS_LOG(EXCEPTION) << "input x dims must >=2 while got " << input_dims << ".";
    return false;
  }
  input_columns = x_shape[input_dims - 1];
  input_rows = x_shape[input_dims - num2];
  input_numelements = static_cast<size_t>(inputs[0]->size / sizeof(T));

  size_t diagonal_dims = diagonal_shape.size();
  diagonal_columns = diagonal_shape[diagonal_dims - 1];
  diagonal_rows = 1;
  if (diagonal_dims > 1) {
    diagonal_rows = diagonal_shape[diagonal_dims - num2];
  }

  k_len = static_cast<size_t>(inputs[num2]->size / sizeof(int32_t));
  k_lower = 0;
  k_upper = 0;
  auto k_Data = reinterpret_cast<int32_t *>(inputs[num2]->addr);
  MS_EXCEPTION_IF_NULL(k_Data);
  if (k_len == 0 || k_len > num2) {
    MS_LOG(EXCEPTION) << "k must have only one or two elements, received " << k_len << "elements.";
    return false;
  }
  k_lower = k_Data[0];
  k_upper = k_Data[0];
  if (k_len == num2) {
    k_upper = k_Data[1];
  }
  if (!(k_lower <= k_upper)) {
    MS_LOG(EXCEPTION) << " k[0] must not be larger than k[1] . ,received " << k_lower << " is larger than " << k_upper;
  }
  max_diag_len = std::min(input_rows + std::min(k_upper, zero), input_columns + std::min(-k_lower, zero));

  return MatrixSetDiagV3CPUKernel<T>::DoLaunch(inputs, outputs);
}

template <typename T>
void MatrixSetDiagV3CPUKernel<T>::singleCal(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  auto output_data = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_data);
  auto diagonal_data = reinterpret_cast<T *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(diagonal_data);
  auto input_data = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_data);
  if (k_len == 1 || (k_len == num2 && k_lower == k_upper)) {
    for (size_t elem = 0; elem < input_numelements; ++elem) {
      int64_t t = SizeToLong(elem % (input_rows * input_columns));
      int64_t index = SizeToLong(elem / (input_rows * input_columns));
      int64_t m = t / input_columns;
      int64_t n = t % input_columns;
      int64_t x = n - std::max(k_upper, zero);
      if (n - m == k_upper)
        output_data[elem] = diagonal_data[index * diagonal_columns + x];
      else
        output_data[elem] = input_data[elem];
    }
  } else {
    for (size_t elem = 0; elem < input_numelements; ++elem) {
      int64_t t = SizeToLong(elem % (input_rows * input_columns));
      int64_t index = SizeToLong(elem / (input_rows * input_columns));
      int64_t m = t / input_columns;
      int64_t n = t % input_columns;
      int64_t d = n - m;
      if (d >= k_lower && d <= k_upper) {
        int64_t x = k_upper - d;
        int64_t offset = 0;
        if (((align == "RIGHT_LEFT" || align == "RIGHT_RIGHT") && d >= 0) ||
            ((align == "LEFT_RIGHT" || align == "RIGHT_RIGHT") && d <= 0)) {
          offset = max_diag_len - std::min(input_columns - std::max(d, zero), input_rows + std::min(d, zero));
        }
        int64_t y = n - std::max(d, zero) + offset;
        output_data[elem] = diagonal_data[index * diagonal_rows * diagonal_columns + x * diagonal_columns + y];
      } else {
        output_data[elem] = input_data[elem];
      }
    }
  }
}

template <typename T>
bool MatrixSetDiagV3CPUKernel<T>::DoLaunch(const std::vector<kernel::AddressPtr> &inputs,
                                           const std::vector<kernel::AddressPtr> &outputs) {
  auto output_data = reinterpret_cast<T *>(outputs[0]->addr);
  MS_EXCEPTION_IF_NULL(output_data);
  auto diagonal_data = reinterpret_cast<T *>(inputs[1]->addr);
  MS_EXCEPTION_IF_NULL(diagonal_data);
  auto input_data = reinterpret_cast<T *>(inputs[0]->addr);
  MS_EXCEPTION_IF_NULL(input_data);

  // 64K前单核计算，64K后所有核计算
  size_t input_size = inputs[0]->size;
  if (input_size < kParallelDataNum) {
    MatrixSetDiagV3CPUKernel<T>::singleCal(inputs, outputs);
  } else {
    auto task = [this, &diagonal_data, &output_data, &input_data](size_t start, size_t end) {
      if (k_len == 1 || (k_len == num2 && k_lower == k_upper)) {
        for (size_t elem = start; elem < end; ++elem) {
          int64_t t = SizeToLong(elem % (input_rows * input_columns));
          int64_t index = SizeToLong(elem / (input_rows * input_columns));
          int64_t m = t / input_columns;
          int64_t n = t % input_columns;
          int64_t x = n - std::max(k_upper, zero);
          if (n - m == k_upper)
            output_data[elem] = diagonal_data[index * diagonal_columns + x];
          else
            output_data[elem] = input_data[elem];
        }
      } else {
        for (size_t elem = start; elem < end; ++elem) {
          int64_t t = SizeToLong(elem % (input_rows * input_columns));
          int64_t index = SizeToLong(elem / (input_rows * input_columns));
          int64_t m = t / input_columns;
          int64_t n = t % input_columns;
          int64_t d = n - m;
          if (d >= k_lower && d <= k_upper) {
            int64_t x = k_upper - d;
            int64_t offset = 0;
            if (((align == "RIGHT_LEFT" || align == "RIGHT_RIGHT") && d >= 0) ||
                ((align == "LEFT_RIGHT" || align == "RIGHT_RIGHT") && d <= 0)) {
              offset = max_diag_len - std::min(input_columns - std::max(d, zero), input_rows + std::min(d, zero));
            }
            int64_t y = n - std::max(d, zero) + offset;
            output_data[elem] = diagonal_data[index * diagonal_rows * diagonal_columns + x * diagonal_columns + y];
          } else {
            output_data[elem] = input_data[elem];
          }
        }
      }
    };
    CPUKernelUtils::ParallelFor(task, input_numelements);
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore

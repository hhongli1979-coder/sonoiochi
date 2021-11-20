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
#include<string>
#include "runtime/device/cpu/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kMatrixSetDiagV3InputsNum = 3;
constexpr size_t kMatrixSetDiagV3OutputsNum = 1;

const int64_t kParallelDataNum = 64 * 1024;

}  // namespace

template <typename T>
void MatrixSetDiagV3CPUKernel<T>::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);

  kernel_name_ = AnfAlgo::GetCNodeName(kernel_node);
  x_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  diagonal_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  k_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 2);
  output_shape= AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

  auto align = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "align");
  if(!(align == "" || align == "RIGHT_LEFT" || align == "RIGHT_RIGHT" ||
		align == "LEFT_LEFT" || align == "LEFT_RIGHT")){
    MS_LOG(EXCEPTION) <<"Attr 'align' of 'MatrixSetDiagV3' is not in: 'LEFT_RIGHT', "
	                    "'RIGHT_LEFT', 'LEFT_LEFT', 'RIGHT_RIGHT'.";
  }

  auto diagonal_data_type = AnfAlgo::GetInputDeviceDataType(kernel_node, 1);
  input_dtype = AnfAlgo::GetInputDeviceDataType(kernel_node, 0);
  auto output_data_type = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);

  if(diagonal_data_type != input_dtype){
    MS_LOG(EXCEPTION) <<"The data type of input(x) need be same with input(diagonal).";
  }

  if(input_dtype != output_data_type){
    MS_LOG(EXCEPTION) <<"The data type of input(x) need be same with output.";
  }
}

template <typename T>
bool MatrixSetDiagV3CPUKernel<T>::Launch(const std::vector<kernel::AddressPtr> &inputs,
const std::vector<kernel::AddressPtr> &workspace, const std::vector<kernel::AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMatrixSetDiagV3InputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMatrixSetDiagV3OutputsNum, kernel_name_);
  bool ret;
  switch (input_dtype) {
    case kNumberTypeInt8:
      ret = DoLaunch<int8_t>(inputs, outputs);
      break;
    case kNumberTypeInt16:
      ret = DoLaunch<int16_t>(inputs, outputs);
      break;
    case kNumberTypeInt32:
      ret = DoLaunch<int32_t>(inputs, outputs);
      break;
    case kNumberTypeInt64:
      ret = DoLaunch<int64_t>(inputs, outputs);
      break;
    case kNumberTypeUInt8:
      ret = DoLaunch<uint8_t>(inputs, outputs);
      break;
    case kNumberTypeUInt16:
      ret = DoLaunch<uint16_t>(inputs, outputs);
      break;
    case kNumberTypeUInt32:
      ret = DoLaunch<uint32_t>(inputs, outputs);
      break;
    case kNumberTypeUInt64:
      ret = DoLaunch<uint64_t>(inputs, outputs);
      break;
    case kNumberTypeFloat64:
      ret = DoLaunch<double>(inputs, outputs);
      break;
    case kNumberTypeFloat32:
      ret = DoLaunch<float>(inputs, outputs);
      break;
    case kNumberTypeFloat16:
      ret = DoLaunch<float16>(inputs, outputs);
      break;
    default:
      MS_LOG(EXCEPTION) <<"MatrixSetDiagV3 kernel data type not support.";
      ret = false;
      break;
  }
  return ret;
}


template <typename T>
bool MatrixSetDiagV3CPUKernel<T>::DoLaunch(const std::vector<kernel::AddressPtr> &inputs,
const std::vector<kernel::AddressPtr> &outputs) {
  int64_t input_dims = x_shape.size();
  int64_t input_columns = x_shape[input_dims - 1];
  int64_t input_rows = x_shape[input_dims - 2];
  auto input_data = reinterpret_cast<T *>(inputs[0]->addr);
  int64_t input_numelements = inputs[0]->size / sizeof(T);

  int64_t diagonal_dims = diagonal_shape.size();
  int64_t diagonal_columns = diagonal_shape[diagonal_dims - 1];
  int64_t diagonal_rows = 1;
  if (diagonal_dims > 1){
    diagonal_rows = diagonal_shape[diagonal_dims - 2];}
  auto diagonal_data = reinterpret_cast<T *>(inputs[1]->addr);


  int64_t k_len = inputs[2]->size / sizeof(int32_t);
  int64_t k_lower = 0;
  int64_t k_upper = 0;
  auto k_Data = reinterpret_cast<int32_t *>(inputs[2]->addr);
  if (k_len <= 0 || k_len > 2) {
    MS_LOG(EXCEPTION) <<"k must have only one or two elements, received "<<k_len<<"elements.";
	return false;
  }
  k_lower = k_Data[0];
  k_upper = k_Data[0];
  if (k_len == 2){
    k_upper = k_Data[1];
  }
  if(!(k_lower <= k_upper)){
    MS_LOG(EXCEPTION) <<" k[0] must not be larger than k[1] . ,received "
                      <<k_lower<<" is larger than "<<k_upper;
  }

  auto align = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "align");
  if (align == "") align = "RIGHT_LEFT";

  auto output_data = reinterpret_cast<T *>(outputs[0]->addr);

  const int64_t zero = 0;
  int64_t max_diag_len = std::min(input_rows + std::min(k_upper, zero),
                                  input_columns + std::min(-k_lower, zero));

  // Fill the output diagonal.64K前单核计算，64K后所有核计算
  uint64_t input_size = inputs[0]->size;
  if (input_size < kParallelDataNum) {
    if (k_len == 1 || (k_len == 2 && k_lower == k_upper)) {
      for (int64_t elem = 0; elem < input_numelements; ++elem) {
        int64_t t = elem % (input_rows * input_columns);
        int64_t index = elem / (input_rows * input_columns);
        int64_t m = t / input_columns;
        int64_t n = t % input_columns;
        int64_t x = n - std::max(k_upper, zero);
        if (n - m == k_upper)
          output_data[elem] = diagonal_data[index * diagonal_columns + x];
        else
          output_data[elem] = input_data[elem];
      }
    } else {
      for (int64_t elem = 0; elem < input_numelements; ++elem) {
        int64_t t = elem % (input_rows * input_columns);
        int64_t index = elem / (input_rows * input_columns);
        int64_t m = t / input_columns;
        int64_t n = t % input_columns;
        int64_t d = n - m;
        if (d >= k_lower && d <= k_upper) {
          int64_t x = k_upper - d;
          int64_t offset = 0;
          if (((align == "RIGHT_LEFT" || align == "RIGHT_RIGHT") && d >= 0) ||
              ((align == "LEFT_RIGHT" || align == "RIGHT_RIGHT") && d <= 0)) {
            offset = max_diag_len - std::min(input_columns - std::max(d, zero),
                                             input_rows + std::min(d, zero));
          }
          int64_t y = n - std::max(d, zero) + offset;
          output_data[elem] =
              diagonal_data[index * diagonal_rows * diagonal_columns +
                            x * diagonal_columns + y];
        } else
          output_data[elem] = input_data[elem];
      }
    }
  } else {
    auto sharder_matrix_set_diag_v3 = [&](size_t start, size_t end) {
      if (k_len == 1 || (k_len == 2 && k_lower == k_upper)) {
        for (int64_t elem = start; elem < end; ++elem) {
          int64_t t = elem % (input_rows * input_columns);
          int64_t index = elem / (input_rows * input_columns);
          int64_t m = t / input_columns;
          int64_t n = t % input_columns;
          int64_t x = n - std::max(k_upper, zero);
          if (n - m == k_upper)
            output_data[elem] = diagonal_data[index * diagonal_columns + x];
          else
            output_data[elem] = input_data[elem];
        }
      } else {
        for (int64_t elem = start; elem < end; ++elem) {
          int64_t t = elem % (input_rows * input_columns);
          int64_t index = elem / (input_rows * input_columns);
          int64_t m = t / input_columns;
          int64_t n = t % input_columns;
          int64_t d = n - m;
          if (d >= k_lower && d <= k_upper) {
            int64_t x = k_upper - d;
            int64_t offset = 0;
            if (((align == "RIGHT_LEFT" || align == "RIGHT_RIGHT") && d >= 0) ||
                ((align == "LEFT_RIGHT" || align == "RIGHT_RIGHT") && d <= 0)) {
              offset =
                  max_diag_len - std::min(input_columns - std::max(d, zero),
                                          input_rows + std::min(d, zero));
            }
            int64_t y = n - std::max(d, zero) + offset;
            output_data[elem] =
                diagonal_data[index * diagonal_rows * diagonal_columns +
                              x * diagonal_columns + y];
          } else
            output_data[elem] = input_data[elem];
        }
      }
    };
    CpuKernelUtils::ParallelFor(sharder_matrix_set_diag_v3, input_numelements);
  }
  return true;
}

}  // namespace kernel
}  // namespace mindspore

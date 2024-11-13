/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <iostream>
#include <vector>

#include "ms_extension.h"

using Tensor = mindspore::custom::Tensor;
using DTYPE = float;

Tensor custom_op1(const Tensor &tensor_input_1, const Tensor &tensor_input_2, int input_3) {
  auto tensor_output = Tensor::Empty(tensor_input_1.data_type(), tensor_input_1.shape());
  DTYPE *output_data = static_cast<DTYPE *>(tensor_output.device_data());

  auto *input_data_1 = static_cast<const DTYPE *>(tensor_input_1.device_data());
  auto *input_data_2 = static_cast<const DTYPE *>(tensor_input_2.device_data());

  for (size_t idx = 0; idx < tensor_input_1.DataSize(); idx++) {
    output_data[idx] = (input_data_1[idx] + input_data_2[idx]) * static_cast<DTYPE>(input_3);
  }
  return tensor_output;
}

Tensor custom_op2(const Tensor &tensor_input_1, const Tensor &tensor_input_2, int input_3) {
  auto tensor_output = Tensor::Empty(tensor_input_1.data_type(), tensor_input_1.shape());
  DTYPE *output_data = static_cast<DTYPE *>(tensor_output.device_data());

  auto *input_data_1 = static_cast<const DTYPE *>(tensor_input_1.device_data());
  auto *input_data_2 = static_cast<const DTYPE *>(tensor_input_2.device_data());

  for (size_t idx = 0; idx < tensor_input_1.DataSize(); idx++) {
    output_data[idx] = (input_data_1[idx] - input_data_2[idx]) * static_cast<DTYPE>(input_3);
  }
  return tensor_output;
}

Tensor custom_op3(const Tensor &tensor_input_1, const Tensor &tensor_input_2) {
  auto tensor_output = Tensor::Empty(tensor_input_1.data_type(), tensor_input_1.shape());
  DTYPE *output_data = static_cast<DTYPE *>(tensor_output.device_data());

  auto *input_data_1 = static_cast<const DTYPE *>(tensor_input_1.device_data());
  auto *input_data_2 = static_cast<const DTYPE *>(tensor_input_2.device_data());

  for (size_t idx = 0; idx < tensor_input_1.DataSize(); idx++) {
    output_data[idx] = (input_data_1[idx] + input_data_2[idx]);
  }
  return tensor_output;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("op1", &custom_op1, "the result is: (a + b) * c");
  m.def("op2", &custom_op2, "the result is: (a - b) * c");
  m.def("op3", &custom_op3, "the result is: a + b");
}

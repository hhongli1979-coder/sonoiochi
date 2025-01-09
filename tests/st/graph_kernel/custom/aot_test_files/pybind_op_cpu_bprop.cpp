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

#include "ms_extension.h"

using Tensor = ms::Tensor;
using DTYPE = float;

Tensor fwd_my_mul(const Tensor &tensor_x, const Tensor &tensor_input_2) {
  auto dx = Tensor::Empty(tensor_x.dtype(), tensor_input_1.shape());
  DTYPE *output_data = static_cast<DTYPE *>(dx.device_data());

  auto *input_data_1 = static_cast<DTYPE *>(tensor_input_1.device_data());
  auto *input_data_2 = static_cast<DTYPE *>(tensor_input_2.device_data());

  for (size_t idx = 0; idx < tensor_input_1.numel(); idx++) {
    output_data[idx] = input_data_1[idx] * input_data_2[idx];
  }
  return tensor_output;
}

std::tuple<Tensor, Tensor> bwd_my_mul(const Tensor &x, const Tensor &y, const Tensor &out, const Tensor &dout) {
  auto dx = Tensor::Empty(x.dtype(), x.shape());
  auto dy = Tensor::Empty(y.dtype(), y.shape());

  DTYPE *output_data = static_cast<DTYPE *>(dx.device_data());
  auto *input_data_1 = static_cast<DTYPE *>(x.device_data());
  auto *input_data_2 = static_cast<DTYPE *>(y.device_data());

  for (size_t idx = 0; idx < x.numel(); idx++) {
    output_data[idx] = (input_data_1[idx] - input_data_2[idx]) * input_3;
  }
  return dx;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("my_mul", &fwd_my_mul, "the result is: a * b");
  m.def("bwd_my_mul", &bwd_my_mul, "the gradient of my_mul");
}

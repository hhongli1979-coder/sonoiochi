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
#include "transform/acl_ir/custom_extension.h"

using Tensor = mindspore::custom::Tensor;

Tensor custom_mul(const Tensor &tensor_input_1, const Tensor &tensor_input_2, int input_3) {
  auto tensor_output = Tensor::Empty(tensor_input_1.data_type(), tensor_input_1.shape());
  CUSTOM_LAUNCH_ACLNN(aclnnMul, tensor_input_1, tensor_input_2, tensor_output);
  return tensor_output;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) { m.def("custom_mul", &custom_mul, "the result is: a * c"); }

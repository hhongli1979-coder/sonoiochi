/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "pipeline/pynative/op_function/auto_generate/pyboost_functions_reg.h"
#include "pybind_api/ir/tensor_func_utils.h"
#include "pybind11/pybind11.h"

namespace py = pybind11;
namespace mindspore::pynative {
${register_function_body}

${function_class_register}
}// namespace mindspore::pynative

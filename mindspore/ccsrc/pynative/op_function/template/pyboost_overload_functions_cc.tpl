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
#include "ir/named.h"
#include "include/common/pybind_api/api_register.h"
<<<<<<< HEAD:mindspore/ccsrc/pynative/op_function/template/pyboost_overload_functions_cc.tpl
#include "mindspore/ccsrc/pynative/op_function/auto_generate/tensor_func_utils.h"
#include "pynative/op_function/converter.h"
#include "frontend/ir/arg_handler.h"
#include "pipeline/jit/trace/trace_recorder.h"
#include "pynative/op_function/auto_generate/pyboost_functions.h"
#include "pynative/op_function/customize/direct_ops.h"
${ops_inc}
=======
#include "pybind_api/ir/tensor_register/auto_generate/tensor_func_utils.h"
#include "pipeline/pynative/op_function/converter.h"
#include "pybind_api/ir/arg_handler.h"
#include "pipeline/pynative/op_function/auto_generate/pyboost_functions.h"
#include "pybind_api/ops/direct_ops.h"
>>>>>>> parent of 0bbaf28b8d5 (1.Revert "回退 'Pull Request !80777 : Convert the mindspore library from static to shared'"):mindspore/ccsrc/pipeline/pynative/op_function/template/pyboost_overload_functions_cc.tpl


namespace mindspore::pynative {
${mint_func_classes_def}

void RegisterFunctional(py::module *m) {
  ${pybind_register_code}
}
}  // namespace mindspore::pynative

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

#include "include/pyfunc/pyboost_func_handler.h"

#include "include/common/factory/ms_factory.h"
#include "include/common/factory/func_factory.h"
#include "pybind_api/ir/primitive_py.h"

namespace mindspore::pyfunc {
EvalFunctionPtr GetEvalFuncPtr(const py::object &key) {
  if (!py::isinstance<py::str>(key)) {
    MS_LOG(EXCEPTION) << "Get eval func need key is str.";
  }
  auto func_name = py::cast<std::string>(key);
  return common::EvalFunctionFactory::GetEvalFunction(func_name);
}

py::object CallEvalFuncPtr(const py::object &key, const py::list &args) {
  auto eval_fun = GetEvalFuncPtr(key);
  return eval_fun(args);
}
}  // namespace mindspore::pyfunc

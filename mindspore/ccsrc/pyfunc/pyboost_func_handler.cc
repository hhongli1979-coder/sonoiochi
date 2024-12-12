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
#include "mindspore/ccsrc/pipeline/pynative/op_function/func_factory.h"
#include "pybind_api/ir/primitive_py.h"

namespace mindspore::pyfunc {

inline py::object MSTensor2PTTensor(const py::list &args) { return {}; }

inline py::object PTTensor2MSTensor(const py::list &args) { return {}; }

inline py::object CallPrimFuncEvalFunc(const py::object &key, const py::list &args) {
  static std::unordered_map<std::string, PrimitiveFunctionAdapterPtr> cache_func_adapter{};
  if (!py::isinstance<py::str>(key)) {
    MS_LOG(EXCEPTION) << "Get eval func need key is str.";
  }
  auto func_name = py::cast<std::string>(key);
  auto func_adaper_iter = cache_func_adapter.find(func_name);
  if (func_adaper_iter != cache_func_adapter.end()) {
    auto func_adaper = func_adaper_iter->second;
    return func_adaper->Call(args);
  }
  auto func_adaper = kernel::Factory<PrimitiveFunctionAdapter>::Instance().Create(func_name);
  if (!func_adaper) {
    MS_LOG(EXCEPTION) << "Get eval func from factory failed, fun_name_key: " << func_name;
  }
  (void)cache_func_adapter.emplace(func_name, func_adaper);
  return func_adaper->Call(args);
}

py::object CallEvalFunc(const py::object &key, const py::list &args) { return CallPrimFuncEvalFunc(key, args); }

EvalFunctionPtr EvalFunctionPtr(const py::object &key) {
  if (!py::isinstance<py::str>(key)) {
    MS_LOG(EXCEPTION) << "Get eval func need key is str.";
  }
  auto func_name = py::cast<std::string>(key);
  return pynative::EvalFunctionFactory::GetEvalFunction(func_name);
}
}  // namespace mindspore::pyfunc

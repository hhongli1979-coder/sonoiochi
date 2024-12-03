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

#include "include/mindtorch/fetch_pyboost_func_handler.h"

#include "pybind11/pybind11.h"
#include "include/common/factory/ms_factory.h"
#include "pybind_api/ir/primitive_py.h"

namespace py = pybind11;
class PrimitiveFunctionAdapter;
namespace mindspore::mindtorch {
py::object CallEvalFunc(py::object key, const py::list &args) {
  if (!py::isinstance<py::str>(key)) {
    MS_LOG(EXCEPTION) << "Get eval func need key is str.";
  }
  std::string func_name = py::cast<std::string>(key);
  auto func_adaper = kernel::Factory<mindspore::PrimitiveFunctionAdapter>::Instance().Create(func_name);
  if(!func_adaper) {
    MS_LOG(EXCEPTION) << "Get eval func from factory failed, fun_name_key: " << func_name;
  }
  return func_adaper->Call(args);
}
}  // namespace mindspore::mindtorch

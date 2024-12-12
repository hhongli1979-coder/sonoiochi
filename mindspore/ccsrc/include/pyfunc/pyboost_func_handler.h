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

#ifndef MINDSPORE_CCSRC_INCLUDE_MINDTORCH_FETCH_PYBOOST_FUNC_HANDLER_H_
#define MINDSPORE_CCSRC_INCLUDE_MINDTORCH_FETCH_PYBOOST_FUNC_HANDLER_H_

#include "api/visible.h"
#include "pybind11/pybind11.h"

namespace py = pybind11;
using EvalFunctionPtr = py::object (*)(const py::list &args);

namespace mindspore::pyfunc {
MS_API py::object CallEvalFunc(const py::object &key, const py::list &args);
MS_API EvalFunctionPtr GetEvalFuncPtr(const py::object &key);
}  // namespace mindspore::pyfunc
#endif  // MINDSPORE_CCSRC_INCLUDE_MINDTORCH_FETCH_PYBOOST_FUNC_HANDLER_H_

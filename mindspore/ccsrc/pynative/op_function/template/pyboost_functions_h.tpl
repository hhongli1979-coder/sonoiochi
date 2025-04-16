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

#include "pynative/pynative_utils.h"
#include "pybind11/pybind11.h"
<<<<<<< HEAD:mindspore/ccsrc/pynative/op_function/template/pyboost_functions_h.tpl
=======
#include "mindspore/core/include/ir/anf.h"
>>>>>>> parent of 0bbaf28b8d5 (1.Revert "回退 'Pull Request !80777 : Convert the mindspore library from static to shared'"):mindspore/ccsrc/pybind_api/ops/direct_ops.h

namespace py = pybind11;
namespace mindspore::pynative {
//primitive to pyboost op
${prim_func_list}

<<<<<<< HEAD:mindspore/ccsrc/pynative/op_function/template/pyboost_functions_h.tpl
//pyboost op api
${op_func_list}
}// namespace mindspore::pynative
=======
py::object Empty(const py::list &args);
py::object EmptyLike(const py::list &args);
py::object NewEmpty(const py::list &args);
py::object Pyboost_Empty_Base(const PrimitivePtr &prim, const py::list &args);
}  // namespace mindspore::pynative
>>>>>>> parent of 0bbaf28b8d5 (1.Revert "回退 'Pull Request !80777 : Convert the mindspore library from static to shared'"):mindspore/ccsrc/pybind_api/ops/direct_ops.h

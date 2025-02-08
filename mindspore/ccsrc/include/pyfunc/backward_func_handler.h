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

#ifndef MINDSPORE_CCSRC_INCLUDE_BACKWARD_FUNC_HANDLER_H_
#define MINDSPORE_CCSRC_INCLUDE_BACKWARD_FUNC_HANDLER_H_

#include <string>
#include <vector>
#include "api/visible.h"
#include "pybind11/pybind11.h"
namespace py = pybind11;
namespace mindspore::pyfunc {
typedef enum { NULL_IDX = 0, DEPRECATED_IO_IDX, INPUT_IDX, OUTPUT_IDX, IO_IDX } IOUseStatus;
MS_API std::vector<py::object> CallBackwardFunc(const py::object &prim_name, const py::list &inputs,
                                                const py::object &out, const py::object &dout,
                                                const std::vector<size_t> &gradient_indexes);
MS_API IOUseStatus GetIOUnusedIdx(const std::string &prim_name, std::vector<size_t> *input_index,
                                  std::vector<size_t> *output_index);
}  // namespace mindspore::pyfunc
#endif  // MINDSPORE_CCSRC_INCLUDE_BACKWARD_FUNC_HANDLER_H_

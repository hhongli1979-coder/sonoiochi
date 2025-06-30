/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_OP_FUNCTION_CUSTOMIZE_PYBOOST_VIEW_IMPL_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_OP_FUNCTION_CUSTOMIZE_PYBOOST_VIEW_IMPL_H_
#include "ir/primitive.h"
#include "pybind11/pybind11.h"
namespace mindspore {
namespace view {
namespace py = pybind11;
py::object Pyboost_Reshape_Impl(const PrimitivePtr &prim,
                                const std::vector<ops::OP_DTYPE> &source_type,
                                const ValuePtr &input,
                                const std::vector<int64_t> &shape);
py::object Pyboost_ExpandDims_Impl(const PrimitivePtr &prim,
                                   const std::vector<ops::OP_DTYPE> &source_type,
                                   const ValuePtr &input_x,
                                   const int64_t &axis);
}
}
#endif //MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_OP_FUNCTION_CUSTOMIZE_PYBOOST_VIEW_IMPL_H_

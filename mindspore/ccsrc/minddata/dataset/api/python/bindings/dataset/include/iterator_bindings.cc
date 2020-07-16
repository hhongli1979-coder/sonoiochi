/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/stl_bind.h"
#include "pybind11/numpy.h"

#include "minddata/dataset/api/python/pybind_register.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/core/constants.h"
#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/include/iterator.h"
#include "minddata/dataset/engine/dataset_iterator.h"

namespace mindspore {
namespace dataset {

PYBIND_REGISTER(Iterator, 0, ([](const py::module *m) {
                  (void)py::class_<api::Iterator, std::shared_ptr<api::Iterator>>(*m, "Iterator")
                    .def("GetNextAsMap", [](api::Iterator &self) {
                        TensorMap row;
                        py::dict output;
                        {
                        py::gil_scoped_release gil_release;
                        self.GetNextRow(&row);
                        }
                        // Generate Python dict as return
                        for (auto el : row) {
                        output[common::SafeCStr(el.first)] = el.second;
                        }
                        return output;
                    })
                    .def("GetNextAsList", [](api::Iterator &self) {
                        TensorMap row;
                        py::list output;
                        {
                        py::gil_scoped_release gil_release;
                        self.GetNextRow(&row);
                        }
                        // Generate Python list as return
                        for (auto el : row) {
                        output.append(el.second);
                        }
                        return output;
                    });
                }));

}  // namespace dataset
}  // namespace mindspore

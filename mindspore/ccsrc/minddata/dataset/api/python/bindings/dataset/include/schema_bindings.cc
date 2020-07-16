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

#include "minddata/dataset/api/python/pybind_register.h"
#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/core/constants.h"
#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/include/datasets.h"

namespace mindspore {
namespace dataset {

PYBIND_REGISTER(SchemaObj, 0, ([](const py::module *m) {
                  (void)py::class_<api::SchemaObj, std::shared_ptr<api::SchemaObj>>(
                    *m, "SchemaObj", "to create a SchemaObj")
                    .def_static("Schema", [](std::string schema_file) {
                        // if (!schema_file) {
                        //     *schema_file = "";
                        // }
                        return api::Schema(schema_file);
                    }, py::arg("schema_file") = py::none())

                    .def("add_column", [](api::SchemaObj &self, std::string name, 
                                            TypeId de_type, std::vector<int32_t> shape){
                        return self.add_column(name, de_type, shape);
                    })
                    .def("add_column", [](api::SchemaObj &self, std::string name, 
                                            std::string de_type, std::vector<int32_t> shape){
                        return self.add_column(name, de_type, shape);
                    })
                    .def("to_json", &api::SchemaObj::to_json)
                    .def("to_string", &api::SchemaObj::to_string)

                    .def("set_dataset_type", [](api::SchemaObj &self, std::string dataset_type){
                        self.set_dataset_type(dataset_type);
                    })
                    .def("set_num_rows", [](api::SchemaObj &self, int32_t num_rows){
                        self.set_num_rows(num_rows);
                    })
                    .def("get_num_rows", &api::SchemaObj::get_num_rows);
                }));

}  // namespace dataset
}  // namespace mindspore

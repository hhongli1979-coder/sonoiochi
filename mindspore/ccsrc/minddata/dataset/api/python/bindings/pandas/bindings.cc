/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/api/python/pybind_conversion.h"
#include "minddata/dataset/api/python/pybind_register.h"

#include "minddata/dataset/pandas/pandas_util.h"

namespace mindspore {
namespace dataset {
PYBIND_REGISTER(
  PandasUtil, 0, ([](const py::module *m) {
    (void)py::class_<PandasUtil>( *m, "PandasUtil")
      .def_static("read_csv_offset", &PandasUtil::read_csv_offset, py::return_value_policy::copy);}));

}  // namespace dataset
}  // namespace mindspore

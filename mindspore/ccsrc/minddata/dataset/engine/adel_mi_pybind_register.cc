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
#include "pybind11/stl.h"
#include "pybind11/stl_bind.h"
#include "minddata/dataset/engine/dbg_services.h"

namespace py = pybind11;
namespace mindspore {
PYBIND11_MODULE(_c_dbg_services, m) {
  m.doc() = "pybind11 debug services api";
  py::class_<DbgServices>(m, "DbgServices")
	  .def(py::init<>())
	  .def("Initialize", &DbgServices::Initialize)
	  .def("AddWatchpoint", &DbgServices::AddWatchpoint)
	  .def("RemoveWatchpoint", &DbgServices::RemoveWatchpoint)
	  .def("CheckWatchpoints", &DbgServices::CheckWatchpoints)
	  .def("ReadTensors", &DbgServices::ReadTensors);

  py::class_<parameter>(m, "parameter")
	  .def(py::init<std::string, bool, double, bool, double>());

  py::class_<watchpoint_hit>(m, "watchpoint_hit")
	  .def(py::init<std::string, uint32_t, int, uint32_t, std::vector<parameter_t>, int32_t, uint32_t>());

  py::class_<tensor_info>(m, "tensor_info")
	  .def(py::init<std::string, uint32_t, uint32_t, uint32_t>());

  py::class_<tensor_data>(m, "tensor_data")
	  .def(py::init<char *, uint64_t, int, std::vector<int64_t>>());
}
} // namespace mindspore

/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "pybind11/functional.h"

namespace mindspore::lite {
namespace py = pybind11;

void InferRunnerPyBind(const py::module &m) {
  py::class_<InferRunner, std::shared_ptr<InferRunner>>(m, "InferRunnerBind")
    .def(py::init<>())
    .def("converter",
         py::overload_cast<converter::FmkType, const std::string &, const std::string &, const std::string &>(
           &InferRunner::Convert))
    .def("build_from_file",
         py::overload_cast<const std::string &, ModelType, const std::shared_ptr<Context> &>(&InferRunner::Build))
    .def("get_inputs", &InferRunner::GetInputs)
    .def("get_outputs", &InferRunner::GetOutputs)
    .def("predict", py::overload_cast<const std::vector<MSTensor> &, std::vector<MSTensor> *, const MSKernelCallBack &,
                                      const MSKernelCallBack &>(&InferRunner::Predict));
}
}
}  // namespace mindspore::lite

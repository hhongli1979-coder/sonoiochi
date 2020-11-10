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

#include "minddata/dataset/api/python/pybind_register.h"

#include "minddata/dataset/engine/python_runtime_context.h"
#include "minddata/dataset/engine/consumers/python_tree_consumer.h"

namespace mindspore {
namespace dataset {
PYBIND_REGISTER(TreeConsumer, 0, ([](const py::module *m) {
                  (void)py::class_<TreeConsumer, std::shared_ptr<TreeConsumer>>(*m, "TreeConsumer");
                }));
PYBIND_REGISTER(PythonIteratorConsumer, 1, ([](const py::module *m) {
                  (void)py::class_<PythonIteratorConsumer, TreeConsumer, std::shared_ptr<PythonIteratorConsumer>>(
                    *m, "PythonIteratorConsumer")
                    .def(py::init<int32_t>())
                    .def("Init", [](PythonIteratorConsumer &self,
                                    std::shared_ptr<DatasetNode> d) { THROW_IF_ERROR(self.Init(d)); })
                    .def("GetNextAsMap",
                         [](PythonIteratorConsumer &self) {
                           py::dict output;
                           THROW_IF_ERROR(self.GetNextAsDict(&output));
                           return output;
                         })
                    .def("GetNextAsList", [](PythonIteratorConsumer &self) {
                      py::list output;
                      THROW_IF_ERROR(self.GetNextAsList(&output));
                      return output;
                    });
                }));

PYBIND_REGISTER(
  PythonRuntimeContext, 2, ([](const py::module *m) {
    (void)py::class_<PythonRuntimeContext, std::shared_ptr<PythonRuntimeContext>>(*m, "PythonRuntimeContext")
      .def(py::init<>())
      .def("Init", [](PythonRuntimeContext &self) { THROW_IF_ERROR(self.Init()); })
      //                    .def("AssignConsumer",
      //                         [](PythonRuntimeContext &self, std::unique_ptr<PythonIteratorConsumer> x) {
      //                           self.AssignConsumer(std::move(x));
      //                         })
      .def("AssignConsumer", &PythonRuntimeContext::AssignConsumer)
      .def("Terminate", &PythonRuntimeContext::Terminate)
      .def("GetConsumer", &PythonRuntimeContext::GetPythonConsumer, py::return_value_policy::reference);
  }));

PYBIND_REGISTER(BuildVocabConsumer, 1, ([](const py::module *m) {
                  (void)py::class_<BuildVocabConsumer, TreeConsumer, std::shared_ptr<BuildVocabConsumer>>(
                    *m, "BuildVocabConsumer")
                    .def(py::init<>())
                    .def("Init",
                         [](BuildVocabConsumer &self, std::shared_ptr<DatasetNode> d) { THROW_IF_ERROR(self.Init(d)); })
                    .def("Start", [](BuildVocabConsumer &self) { THROW_IF_ERROR(self.Start()); });
                }));

PYBIND_REGISTER(RuntimeContext, 2, ([](const py::module *m) {
                  (void)py::class_<RuntimeContext, std::shared_ptr<RuntimeContext>>(*m, "RuntimeContext")
                    .def(py::init<>())
                    .def("Init", [](RuntimeContext &self) { THROW_IF_ERROR(self.Init()); })
                    .def("AssignConsumer", &RuntimeContext::AssignConsumer)
                    .def("Terminate", &RuntimeContext::Terminate)
                    .def("GetConsumer", &RuntimeContext::GetConsumer, py::return_value_policy::reference);
                }));

}  // namespace dataset
}  // namespace mindspore

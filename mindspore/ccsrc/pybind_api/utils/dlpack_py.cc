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

#include "pybind_api/utils/dlpack_py.h"
#include "pybind_api/utils/dlpack_utils.h"
#include "ir/tensor.h"
#include "frontend/ir/tensor_py.h"

namespace py = pybind11;

namespace mindspore {

// DLPack destructor function for Python capsule
static void DLPackDestructor(PyObject *data) {
  if (MS_LIKELY(!PyCapsule_IsValid(data, "dltensor"))) {
    return;
  }
  DLManagedTensor *dlMTensor = reinterpret_cast<DLManagedTensor *>(PyCapsule_GetPointer(data, "dltensor"));
  dlMTensor->deleter(dlMTensor);
}

// Convert DLPack capsule to MindSpore Tensor
tensor::TensorPtr TensorPybindFromDLPack(const py::object &dlpack_capsule) {
  DLManagedTensor *dlpack = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(dlpack_capsule.ptr(), "dltensor"));
  if (dlpack == nullptr) {
    MS_LOG(EXCEPTION) << "from_dlpack received an invalid capsule. Note that DLTensor capsules can be consumed only "
                         "once, so you might have already constructed a tensor from it once.";
  }
  PyCapsule_SetName(dlpack_capsule.ptr(), "used_dltensor");
  return tensor::DLPackUtils::FromDLPack(dlpack);
}

// Convert MindSpore Tensor to DLPack capsule
py::object TensorPybindToDLPack(const py::object &src) {
  tensor::TensorPtr tensor = tensor::ConvertToTensor(src);
  DLManagedTensor *dlpack = tensor::DLPackUtils::ToDLPack(tensor);
  return py::reinterpret_steal<py::object>(PyCapsule_New(dlpack, "dltensor", DLPackDestructor));
}

// Python binding functions
py::object FromDLPack(py::object dlpack_capsule) {
  tensor::TensorPtr tensor = TensorPybindFromDLPack(dlpack_capsule);
  return py::cast(tensor);
}

py::object ToDLPack(py::object tensor_py) { return TensorPybindToDLPack(tensor_py); }

void RegDLPack(py::module *m) {
  (void)m->def("from_dlpack", &FromDLPack, "Create tensor from DLPack capsule", py::arg("dlpack_capsule"));
  (void)m->def("to_dlpack", &ToDLPack, "Convert tensor to DLPack capsule", py::arg("tensor"));
}

}  // namespace mindspore

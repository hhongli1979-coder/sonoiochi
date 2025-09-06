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

#include <utility>
#include "include/common/pybind_api/api_register.h"
#include "ir/tensor.h"
#include "pybind_api/utils/dlpack_utils.h"

namespace mindspore {
namespace tensor {
class DLPackUtils;
}

TensorPtr FromDLPack(const py::object &dlpack_capsule) {
  DLManagedTensor *dlpack = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(dlpack_capsule.ptr(), "dltensor"));
  MS_EXCEPTION_IF_NULL(dlpack);
  return tensor::DLPackUtils::FromDLPack(dlpack);
}

py::object ToDLPack(const py::object &tensor_py) {
  TensorPtr tensor = py::cast<TensorPtr>(tensor_py);
  MS_EXCEPTION_IF_NULL(tensor);
  DLManagedTensor *dlpack = tensor::DLPackUtils::ToDLPack(tensor);
  MS_EXCEPTION_IF_NULL(dlpack);
  return py::capsule(dlpack, "dltensor", [](PyObject *obj) {
    DLManagedTensor *dlpack = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(obj, "dltensor"));
    if (dlpack && dlpack->deleter) {
      dlpack->deleter(dlpack);
    }
  });
}

void RegDLPack(py::module *m) {
  (void)m->def("from_dlpack", &mindspore::FromDLPack, "Convert DLPack tensor to MindSpore tensor");
  (void)m->def("to_dlpack", &mindspore::ToDLPack, "Convert MindSpore tensor to DLPack tensor");
}
}  // namespace mindspore

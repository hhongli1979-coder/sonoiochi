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

#include "include/common/utils/tensor_py_wrapper.h"
#include "include/common/utils/tensor_py.h"

namespace mindspore {
namespace tensor {

TensorPyWrapper::TensorPyWrapper(py::object input) {
  SetTensorWrapper(input);
  PyObject *py_obj = input.ptr();
  PyType<TensorPyPtr> *tensor = (PyType<TensorPyPtr> *)py_obj;
  SetBaseTensorWrapper(tensor->value->GetBaseTensor());
}

const TensorPyWrapperPtr ConvertToTensorPyOld(const py::handle &obj) {
  printf("in ConvertToTensorPyOld\n");
  TensorPyWrapperPtr result = std::make_shared<TensorPyWrapper>(py::reinterpret_borrow<py::object>(obj));
  return result;
  // return obj.cast<TensorPyWrapperPtr>();
}

const py::object GetTensorFromTensorPyWrapper(TensorPyWrapperPtr self) { return self->GetTensorWrapper(); }

abstract::AbstractBasePtr TensorPyWrapper::ToAbstract() {
  py::object baseTensor = GetTensorWrapper();
  PyObject *py_obj = baseTensor.ptr();
  PyType<TensorPyPtr> *tensor = (PyType<TensorPyPtr> *)py_obj;
  return tensor->value->GetTensor()->ToAbstract();
}

const py::object GetTensorPyFromValue(const ValuePtr &value) {
  printf("get GetTensorPyFromValue 0\n");
  if (value == nullptr) {
    return py::none();
  }

  if (value->isa<Tensor>()) {
    auto tensor = value->cast<TensorPtr>();
    PyObject *tensor_py = TensorPythonInit(std::make_shared<TensorPy>(tensor));
    py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
    return tensor_obj;
  }

  if (value->isa<BaseTensor>()) {
    auto tensor = value->cast<BaseTensorPtr>();
    PyObject *tensor_py = TensorPythonInit(std::make_shared<TensorPy>(tensor));
    py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
    return tensor_obj;
  }
  printf("get GetTensorPyFromValue\n");
  TensorPyWrapperPtr result = value->cast<TensorPyWrapperPtr>();
  py::object back = GetTensorFromTensorPyWrapper(result);
  if (back == py::none()) {
    printf("get GetTensorPyFromValue22\n");
      MS_LOG(ERROR) << "GetTensorPyFromValue back is none";
  }
  return back;
}

}  // namespace tensor
}  // namespace mindspore
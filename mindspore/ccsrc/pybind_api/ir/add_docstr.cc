<<<<<<< HEAD:mindspore/ccsrc/frontend/ir/add_docstr.cc
/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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

#include <string>
#include <vector>
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
py::object add_docstr(py::object obj, py::str doc_str) {
  static std::vector<std::string> all_docs;
  const std::string &doc = doc_str.cast<std::string>();
  all_docs.push_back(doc);
  const char *doc_cstr = all_docs.back().c_str();

  PyObject *obj_ptr = obj.ptr();
  PyTypeObject *type = Py_TYPE(obj_ptr);

  if (type == &PyCFunction_Type) {
    auto *func = reinterpret_cast<PyCFunctionObject *>(obj_ptr);
    if (func->m_ml->ml_doc != nullptr) {
      throw std::runtime_error(std::string("Function '") + func->m_ml->ml_name + "' already has a docstring");
    }
    func->m_ml->ml_doc = doc_cstr;
  } else if (strcmp(type->tp_name, "method_descriptor") == 0) {
    auto *m = reinterpret_cast<PyMethodDescrObject *>(obj_ptr);
    if (m->d_method->ml_doc != nullptr) {
      throw std::runtime_error(std::string("Method '") + m->d_method->ml_name + "' already has a docstring");
    }
    m->d_method->ml_doc = doc_cstr;
  } else if (strcmp(type->tp_name, "getset_descriptor") == 0) {
    auto *g = reinterpret_cast<PyGetSetDescrObject *>(obj_ptr);
    if (g->d_getset->doc != nullptr) {
      throw std::runtime_error(std::string("Attribute '") + g->d_getset->name + "' already has a docstring");
    }
    g->d_getset->doc = doc_cstr;
  } else if (PyType_Check(obj_ptr)) {
    auto *tp = reinterpret_cast<PyTypeObject *>(obj_ptr);
    if (tp->tp_doc != nullptr) {
      throw std::runtime_error(std::string("Type '") + tp->tp_name + "' already has a docstring");
    }
    tp->tp_doc = doc_cstr;
  } else {
    throw std::invalid_argument(std::string("Unsupported type '") + type->tp_name + "' for adding docstring");
  }

  Py_INCREF(obj_ptr);
  return obj;
}

void RegTensorDoc(py::module *m) { (void)m->def("_add_docstr", &add_docstr); }
}  // namespace mindspore
=======
/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <string>
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
py::object add_docstr(py::object obj, py::str doc_str) {
  // Check if the object is an instance method (PyInstanceMethod_Type)
  if (Py_TYPE(obj.ptr()) == &PyInstanceMethod_Type) {
    PyInstanceMethodObject *meth = reinterpret_cast<PyInstanceMethodObject *>(obj.ptr());
    // The underlying function object
    PyObject *func_obj = meth->func;
    if (PyCFunction_Check(func_obj)) {
      PyCFunctionObject *func = reinterpret_cast<PyCFunctionObject *>(func_obj);
      // Directly convert doc_str to std::string
      const std::string &new_doc = doc_str.cast<std::string>();

      // Allocate a new C-style string for ml_doc (as it expects a char*)
      char *doc_cstr = strdup(new_doc.c_str());
      if (!doc_cstr) {
        throw std::runtime_error("Memory allocation failed for docstring");
      }

      // Free the existing ml_doc if necessary and assign the new docstring
      if (func->m_ml->ml_doc) {
        free(const_cast<char *>(func->m_ml->ml_doc));
      }
      func->m_ml->ml_doc = doc_cstr;
    } else {
      throw std::invalid_argument("Cannot add docstring to non-CFunction instance method");
    }
  } else {
    throw std::invalid_argument(std::string("Invalid type '") + Py_TYPE(obj.ptr())->tp_name + "' to add docstring");
  }

  Py_INCREF(obj.ptr());
  return obj;
}

void RegTensorDoc(py::module *m) { (void)m->def("_add_docstr", add_docstr); }
}  // namespace mindspore
>>>>>>> parent of 0bbaf28b8d5 (1.Revert "回退 'Pull Request !80777 : Convert the mindspore library from static to shared'"):mindspore/ccsrc/pybind_api/ir/add_docstr.cc

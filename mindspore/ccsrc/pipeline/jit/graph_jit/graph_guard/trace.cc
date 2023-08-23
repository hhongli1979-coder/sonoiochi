/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "pipeline/jit/graph_jit/graph_guard/trace.h"
#include <map>
#include <vector>
#include "pybind11/pybind11.h"
#include "pybind_api/ir/primitive_py.h"
#include "include/common/utils/convert_utils_py.h"
#include "pipeline/jit/graph_jit/graph_guard/infer.h"
#include "pipeline/jit/graph_jit/utils/utils.h"

namespace mindspore {
namespace jit {
namespace graph {
Trace::Trace(PyObject *pObj, std::shared_ptr<Trace> pOrigin) : obj_(pObj), origin_(pOrigin) {
  if (pOrigin != nullptr) {
    originType_ = pOrigin->GetOriginType();
    curType_ = pOrigin->GetTraceType();
  } else {
    originType_ = Unknown;
    curType_ = Unknown;
  }
  if (obj_ != Py_None && obj_ != NULL) {
    Py_INCREF(obj_);
  }
}

Trace::~Trace() {
  if (obj_ != Py_None && obj_ != NULL) {
    Py_DECREF(obj_);
  }
}

TracePtr Trace::GetOrigin() {
  if (origin_ != nullptr) {
    return origin_;
  } else {
    return nullptr;
  }
}

PyObject *Trace::GetObject() { return obj_; }

TraceType Trace::GetTraceType() { return curType_; }

TraceType Trace::GetOriginType() { return originType_; }

RootTrace::RootTrace(PyObject *pObj, TraceType tt, int index, std::string name, std::string module_name)
    : Trace(pObj, nullptr), idx_(index), name_(name), module_name_(module_name) {
  originType_ = tt;
  curType_ = tt;
}

PyObject *RootTrace::Retrieve(PTraceContext context) {
  PyObject *ret = nullptr;
  switch (curType_) {
    case TraceType::Global: {
      MS_EXCEPTION_IF_CHECK_FAIL(name_.size() > 0, "check trace");
      PyObject *globals = context->f_globals;
      if (!module_name_.empty()) {
        PyObject *mn = PyUnicode_FromString(module_name_.c_str());
        PyObject *mm = PyImport_GetModule(mn);  // ensure module is initialized
        if (mn != nullptr && mm != nullptr) {
          globals = PyModule_GetDict(mm);
        }
        PyErr_Clear();
        Py_XDECREF(mn);
        Py_XDECREF(mm);
      }
      PyObject *key = PyUnicode_FromString(name_.c_str());
      ret = PyObject_GetItem(globals, key);
      if (ret == nullptr) {
        PyErr_Clear();
        ret = PyObject_GetItem(context->f_builtins, key);
        if (ret == nullptr) {
          PyErr_Clear();
        }
      }
      Py_DECREF(key);
      return ret;
    }
    case TraceType::BuiltIn: {
      MS_EXCEPTION_IF_CHECK_FAIL(name_.size() > 0, "check trace");
      PyObject *key = PyUnicode_FromString(name_.c_str());
      ret = PyObject_GetItem(context->f_builtins, key);
      if (ret == nullptr) {
        PyErr_Clear();
        ret = PyObject_GetItem(context->f_globals, key);
        if (ret == nullptr) {
          PyErr_Clear();
        }
      }
      Py_DECREF(key);
      return ret;
    }
    case TraceType::Local:
      ret = context->f_locals;
      break;
    case TraceType::Param:
      ret = context->f_localsplus[idx_];
      break;
    default:
      break;
  }
  if (ret != Py_None && ret != NULL) {
    Py_INCREF(ret);
  }
  return ret;
}

std::string RootTrace::ToString() {
  std::string ret;
  switch (curType_) {
    case TraceType::Global:
      if (!module_name_.empty()) {
        ret = "(global " + module_name_ + ".__dict__[" + name_ + "])";
      } else {
        ret = "f_globals[" + name_ + "]";
      }
      break;
    case TraceType::BuiltIn:
      ret = "f_builtins";
      break;
    case TraceType::Local:
      ret = "f_locals";
      break;
    case TraceType::Param:
      ret = "f_localsplus[";
      ret += std::to_string(idx_);
      ret += "]";
      break;
    default:
      ret = "unknown_root";
      break;
  }
  return ret;
}

ItemTrace::ItemTrace(PyObject *pObj, TracePtr pOrigin, TracePtr pItem) : Trace(pObj, pOrigin), item_(pItem) {
  curType_ = TraceType::Item;
}

TracePtr ItemTrace::GetItem() { return item_; }

PyObject *ItemTrace::Retrieve(PTraceContext context) {
  PyObject *ret = NULL;
  if (origin_ != nullptr && item_ != nullptr) {
    PyObject *pSet = origin_->Retrieve(context);
    PyObject *pItem = item_->Retrieve(context);
    if (pSet != NULL && pItem != NULL) {
      if (PyDict_CheckExact(pSet)) {
        ret = PyDict_GetItem(pSet, pItem);
        Py_INCREF(ret);
      } else {
        ret = PyObject_GetItem(pSet, pItem);
      }
      Py_DECREF(pSet);
      Py_DECREF(pItem);
    }
  }
  return ret;
}

std::string ItemTrace::ToString() {
  std::string ret;
  if (origin_ != nullptr && item_ != nullptr) {
    std::string ori = origin_->ToString();
    std::string itm = item_->ToString();
    ret = ori + "[" + itm + "]";
  }
  return ret;
}

AttrTrace::AttrTrace(PyObject *pObj, TracePtr pOrigin, std::string strAttr) : Trace(pObj, pOrigin), attr_(strAttr) {
  curType_ = TraceType::Attr;
}

std::string AttrTrace::GetAttribute() { return attr_; }

PyObject *AttrTrace::Retrieve(PTraceContext context) {
  PyObject *ret = NULL;
  if (origin_ != nullptr) {
    PyObject *pOrigin = origin_->Retrieve(context);
    if (pOrigin != NULL) {
      PyObject *itemName = PyUnicode_FromString(attr_.c_str());
      if (PyDict_CheckExact(pOrigin)) {
        ret = PyDict_GetItem(pOrigin, itemName);
        Py_INCREF(ret);
      } else {
        ret = PyObject_GetItem(pOrigin, itemName);
      }
      Py_DECREF(itemName);
      Py_DECREF(pOrigin);
    }
  }
  return ret;
}

std::string AttrTrace::ToString() {
  std::string ret;
  if (origin_ != nullptr) {
    std::string ori = origin_->ToString();
    ret = ori + "." + attr_;
  }
  return ret;
}

ConstTrace::ConstTrace(PyObject *pObj, int iIndex) : Trace(pObj, nullptr), index_(iIndex) {
  curType_ = TraceType::Const;
  originType_ = TraceType::Const;
}

int ConstTrace::GetIndex() { return index_; }

PyObject *ConstTrace::Retrieve(PTraceContext context) {
  PyObject *ret = NULL;
  if (obj_ != NULL) {
    Py_INCREF(obj_);
    return obj_;
  }
  if (index_ >= 0 && index_ < PyTuple_GET_SIZE(context->f_code->co_consts)) {
    ret = PyTuple_GET_ITEM(context->f_code->co_consts, index_);
    Py_INCREF(ret);
  } else {
    ret = obj_;
    Py_INCREF(ret);
  }
  return ret;
}

std::string ConstTrace::ToString() {
  std::string ret = "co_consts";
  return ret + "[" + std::to_string(index_) + "]";
}

TypeTrace::TypeTrace(PyObject *pObj, TracePtr pOrigin) : Trace(pObj, pOrigin) {
  pType_ = Py_TYPE(pObj);
  curType_ = TraceType::Type;
}

PyTypeObject *TypeTrace::GetType() { return pType_; }

PyObject *TypeTrace::Retrieve(PTraceContext context) {
  if (origin_ != NULL) {
    PyObject *pOrigin = origin_->Retrieve(context);
    if (pOrigin != NULL) {
      return reinterpret_cast<PyObject *>(Py_TYPE(pOrigin));
    }
  }
  return NULL;
}

std::string TypeTrace::ToString() {
  std::string ret = "type";
  if (origin_ != NULL) {
    ret += "(" + origin_->ToString() + ")";
  }
  return ret;
}

static std::map<int, std::string> g_mapOp = {
  {LOAD_GLOBAL, "LOAD_GLOBAL"}, {LOAD_CONST, "LOAD_CONST"},       {LOAD_ATTR, "LOAD_ATTR"},
  {COMPARE_OP, "COMPARE_OP"},   {CONTAINS_OP, "CONTAINS_OP"},     {IS_OP, "IS_OP"},
  {BUILD_TUPLE, "BUILD_TUPLE"}, {CALL_FUNCTION, "CALL_FUNCTION"}, {BINARY_SUBSCR, "BINARY_SUBSCR"},
};

OpTrace::OpTrace(PyObject *obj, int opcode, int opargs, TraceVector params, std::string name)
    : Trace(obj, nullptr), opcode_(opcode), opargs_(opargs), params_(params), name_(name) {
  curType_ = TraceType::Operation;
}

static bool support_infer_primitive(PyObject *obj) {
  if (py::isinstance<mindspore::PrimitivePyAdapter>(obj)) {
    auto inst = mindspore::jit::graph::InferEngine::GetInstance();
    return inst->SupportInfer(obj);
  } else {
    return false;
  }
}

static bool support_create_primitive(PyObject *obj) {
  if (!obj || !PyType_Check(obj)) {
    return false;
  }
  py::object m = py::reinterpret_steal<py::object>(PyImport_GetModule(py::str("mindspore.ops").ptr()));
  if (!m.ptr()) {
    PyErr_Clear();
    return false;
  }
  py::object t = py::reinterpret_steal<py::object>(PyObject_GetAttrString(m.ptr(), "Primitive"));
  if (PyType_IsSubtype(reinterpret_cast<PyTypeObject *>(obj), reinterpret_cast<PyTypeObject *>((t.ptr())))) {
    return true;
  } else {
    return false;
  }
}

static PyObject *RichCompare(PyObject *left, PyObject *right, int oparg) {
#if (PY_MAJOR_VERSION == 3 && PY_MINOR_VERSION == 7)
  int stat;
  switch (oparg) {
    case PyCmp_IS:
      return left == right ? Py_True : Py_False;
    case PyCmp_IS_NOT:
      return left != right ? Py_True : Py_False;
    case PyCmp_IN:
    case PyCmp_NOT_IN:
      stat = PySequence_Contains(left, right);
      if (stat < 0) {
        return nullptr;
      }
      stat = oparg == PyCmp_IN ? stat : !stat;
      return (stat) ? Py_True : Py_False;
    case PyCmp_EXC_MATCH:
      return nullptr;
    default:
      break;
  }
#endif
  return PyObject_RichCompare(left, right, oparg);
}

PyObject *OpTrace::Retrieve(PTraceContext context) {
  PyObject *ret = NULL;
  std::vector<PyObject *> params;
  bool fail = false;
  for (auto p : params_) {
    params.push_back(p->Retrieve(context));
    if (params.back() == nullptr) {
      MS_LOG(DEBUG) << "Guard Check Retrieve fail for " + p->ToString();
      fail = true;
      break;
    }
  }
  if (fail) {
    for (auto p : params) {
      Py_XDECREF(p);
    }
    return nullptr;
  }
  switch (opcode_) {
    case LOAD_ATTR:
      MS_EXCEPTION_IF_CHECK_FAIL(name_.size(), "check trace");
      ret = PyObject_GetAttrString(params[0], name_.c_str());
      break;
    case COMPARE_OP:
      ret = RichCompare(params[0], params[1], opargs_);
      break;
    case IS_OP:
      ret = ((params[0] == params[1]) ^ opargs_) ? Py_True : Py_False;
      Py_INCREF(ret);
      break;
    case CONTAINS_OP:
      ret = (PySequence_Contains(params[0], params[1]) ^ opargs_) ? Py_True : Py_False;
      Py_INCREF(ret);
      break;
    case CALL_FUNCTION:
      if (support_infer_primitive(params[0])) {
        std::vector<PyObject *> list;
        auto inst = mindspore::jit::graph::InferEngine::GetInstance();
        list.insert(list.begin(), params.begin() + 1, params.end());
        ret = inst->InferPrimitive(params[0], list);
      } else if (support_create_primitive(params[0])) {
        PyObject *tup = PyTuple_New(params.size() - 1);
        for (size_t i = 1; i < params.size(); i++) {
          Py_INCREF(params[i]);
          PyTuple_SetItem(tup, i - 1, params[i]);
        }
        ret = PyObject_Call(params[0], tup, NULL);
        Py_DECREF(tup);
      } else {
        // current only for len
        PyObject *tup = PyTuple_New(1);
        Py_INCREF(params[1]);
        PyTuple_SetItem(tup, 0, params[1]);
        ret = PyObject_Call(params[0], tup, NULL);
        Py_DECREF(tup);
      }
      Py_INCREF(ret);
      break;
    case BUILD_TUPLE:
      ret = PyTuple_New(opargs_);
      for (Py_ssize_t i = 0; i < opargs_; ++i) {
        Py_INCREF(params[i]);
        PyTuple_SetItem(ret, i, params[i]);
      }
      break;
    case BINARY_SUBSCR:
      ret = PyObject_GetItem(params[0], params[1]);
      break;
    default:
      break;
  }
  for (auto p : params) {
    Py_DECREF(p);
  }
  return ret;
}

std::string OpTrace::ToString() {
  std::string ret = "operation ";
  ret += g_mapOp[opcode_] + "(";
  if (params_.size() > 0) {
    for (auto t : params_) {
      ret += t->ToString() + ",";
    }
    ret = ret.substr(0, ret.size() - 1);
  }
  return ret + ")";
}

TracePtr CreateOpTrace(PyObject *obj, int opcode, int opargs, TraceVector params, std::string module_name,
                       std::string name, bool print) {
  if (g_mapOp.find(opcode) == g_mapOp.end()) {
    if (print) {
      GRAGH_JIT_LOG_F("Unsupported bytecode %d args %d!\n", opcode, opargs);
    } else {
      MS_LOG(DEBUG) << "Unsupported bytecode " << opcode << " args " << opargs << "!";
    }
    return nullptr;
  }
  switch (opcode) {
    case LOAD_GLOBAL:
      return std::make_shared<RootTrace>(obj, TraceType::Global, opargs, name, module_name);
    case LOAD_CONST:
      return std::make_shared<ConstTrace>(obj, opargs);
    case LOAD_ATTR:
    case COMPARE_OP:
    case IS_OP:
    case CONTAINS_OP:
      return std::make_shared<OpTrace>(obj, opcode, opargs, params, name);
    case CALL_FUNCTION:
      if (params.size() < 1 || (!support_infer_primitive(params[0]->GetObject()) &&
                                !support_create_primitive(params[0]->GetObject()) && name != "len")) {
        return nullptr;
      }
      return std::make_shared<OpTrace>(obj, opcode, opargs, params, name);
    case BUILD_TUPLE:
    case BINARY_SUBSCR:
      return std::make_shared<OpTrace>(obj, opcode, opargs, params, name);
    default:
      break;
  }
  return nullptr;
}

CustomizedTrace::CustomizedTrace(PyObject *obj, RetrieveFunc rfunc, ToStringFunc sfunc)
    : Trace(obj, nullptr), retrieve_(rfunc), tostring_(sfunc) {}

PyObject *CustomizedTrace::Retrieve(PTraceContext context) { return retrieve_(context); }

std::string CustomizedTrace::ToString() { return tostring_(); }

PyObject *GetObjectFromTrace(PyFrameObject *frame, TracePtr trace) {
  TraceContext context = {frame->f_globals, frame->f_builtins, frame->f_locals, frame->f_localsplus, frame->f_code};
  if (trace != NULL) {
    PyObject *obj = trace->Retrieve(&context);
    if (obj == NULL || obj == Py_None) {
      return obj;
    }
    py::object py_obj = py::reinterpret_borrow<py::object>(obj);
    if (IsStubTensor(py_obj)) {
      py_obj = python_adapter::CallPyObjMethod(py_obj, "stub_sync");
      obj = py_obj.ptr();
      Py_INCREF(obj);
    }
    return obj;
  } else {
    return NULL;
  }
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

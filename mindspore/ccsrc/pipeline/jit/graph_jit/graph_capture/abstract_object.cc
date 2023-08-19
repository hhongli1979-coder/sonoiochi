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
#include "pipeline/jit/graph_jit/graph_capture/abstract_object.h"
#include <algorithm>
#include <string>
#include <utility>
#include <vector>
#include "utils/log_adapter.h"
#include "pipeline/jit/graph_jit/utils/utils.h"
#include "pipeline/jit/graph_jit/pydef.h"

namespace mindspore {
namespace jit {
namespace graph {
#define FIND_MAP_CACHE(map, target) \
  do {                              \
    auto iter = map.find(target);   \
    if (iter != map.end()) {        \
      return iter->second;          \
    }                               \
  } while (0)

#ifdef DEBUG
#define CHECK_PYTHON_EXCEPTION(check_res)       \
  if (PyErr_Occurred()) {                       \
    MS_LOG(DEBUG) << "has an python exception"; \
    MS_ASSERT((check_res) == nullptr);          \
    PyErr_Print();                              \
    PyErr_Clear();                              \
  }
#else
#define CHECK_PYTHON_EXCEPTION(check_res) PyErr_Clear()
#endif

// mindspore graph can accept these value
static const std::set<AObject::Type> kMsSupportedType = {AObject::kTypeInt,    AObject::kTypeBool,
                                                         AObject::kTypeFloat,  AObject::kTypeNone,
                                                         AObject::kTypeString, AObject::kTypeTensor};

MemPool<AbstractObjectBase> AbstractObjectBase::aobject_mem_pool_(__FILE__, __LINE__, "AObject");

// exact equal check
static const std::unordered_map<PyTypeObject *, AObject::Type> exact_type_map = {
  {&PyFunction_Type, AObject::kTypeFunction},
  {&PyMethod_Type, AObject::kTypeBoundMethod},
  {&PyCode_Type, AObject::kTypeCodeObject},
  {&PySlice_Type, AObject::kTypeSlice},
  {&PySet_Type, AObject::kTypeSet},
  {&PyFrozenSet_Type, AObject::kTypeSet},
  {&PyBool_Type, AObject::kTypeBool},
  {&PyFloat_Type, AObject::kTypeFloat},
  {&PyLong_Type, AObject::kTypeInt},
  {&PyList_Type, AObject::kTypeList},
  {&PyTuple_Type, AObject::kTypeTuple},
  {&PyDict_Type, AObject::kTypeDict},
  {&PyType_Type, AObject::kTypeType},
  {&PyUnicode_Type, AObject::kTypeString},
  {&PyModule_Type, AObject::kTypeModule},
  {&PyCFunction_Type, AObject::kTypeCFunction},
  {nullptr, AObject::kTypeUnknown}};

// shouldn't add nullptr to this map
static const std::unordered_map<PyObject *, AObject::Type> const_object_type_map = {
  {Py_Ellipsis, AObject::kTypeEllipsis},
  {Py_None, AObject::kTypeNone},
  {Py_True, AObject::kTypeBool},
  {Py_False, AObject::kTypeBool}};

static const std::vector<std::pair<PyTypeObject *, AObject::Type>> sub_type_map = {
  {&PyModule_Type, AObject::kTypeModule}, {&PyCFunction_Type, AObject::kTypeCFunction}};

static const int fast_type_mask = Py_TPFLAGS_LONG_SUBCLASS | Py_TPFLAGS_LIST_SUBCLASS | Py_TPFLAGS_TUPLE_SUBCLASS |
                                  Py_TPFLAGS_UNICODE_SUBCLASS | Py_TPFLAGS_DICT_SUBCLASS | Py_TPFLAGS_TYPE_SUBCLASS;

const char *AbstractObjectBase::GetTypeDesc(AObject::Type type) {
  switch (type) {
#define ABSTRACT_TYPE_DEF(unit) \
  case AObject::kType##unit:    \
    return "kType" #unit;
#include "abstract_type_kind.def"
#undef ABSTRACT_TYPE_DEF
  }
  return nullptr;
}

bool AbstractObjectBase::IsMindSporeSupportedType() {
  return kMsSupportedType.find(GetType()) != kMsSupportedType.end();
}

std::string AbstractObjectBase::ToString() const { return GetTypeDesc(GetType()); }

AbstractObjectBase::Type AbstractObjectBase::GetPyType(PyTypeObject *tp) {
  FIND_MAP_CACHE(exact_type_map, tp);
  // fast sub type check
  // __builtin_clz(tp->tp_flags & fast_type_mask), or std::countl_zero
  switch (tp->tp_flags & fast_type_mask) {
    case Py_TPFLAGS_LONG_SUBCLASS:
      return kTypeInt;
    case Py_TPFLAGS_LIST_SUBCLASS:
      return kTypeList;
    case Py_TPFLAGS_TUPLE_SUBCLASS:
      return kTypeTuple;
    case Py_TPFLAGS_UNICODE_SUBCLASS:
      return kTypeString;
    case Py_TPFLAGS_DICT_SUBCLASS:
      return kTypeDict;
    case Py_TPFLAGS_TYPE_SUBCLASS:
      return kTypeType;
    default:
      break;
  }
  // sub type check
  for (auto &i : sub_type_map) {
    if (PyType_IsSubtype(tp, i.first)) {
      return i.second;
    }
  }
  return GetMsType(tp);
}

AbstractObjectBase::Type AbstractObjectBase::GetPyType(PyObject *o) {
  if (o == nullptr) {
    return kTypeUnknown;
  }
  FIND_MAP_CACHE(const_object_type_map, o);
  if (PyLong_Check(o)) {
    return (Py_ABS(Py_SIZE(o)) > 2) ? kTypeAnyValue : kTypeInt;
  }
  return GetPyType(Py_TYPE(o));
}

AbstractObjectBase::Type AbstractObjectBase::GetMsType(PyTypeObject *o) {
  if (o == nullptr) {
    return kTypeUnknown;
  }
  /**
   * NOTE:
   * if module reload, these Object will release.
   * only module pointer not change
   */
  py::object t;
  py::object m = py::reinterpret_steal<py::object>(PyImport_GetModule(py::str("mindspore._c_expression").ptr()));
  if (m.ptr() == nullptr) {
    PyErr_Clear();
    return kTypeAnyValue;
  }
  // TODO(30316449): check user defined class
  t = py::reinterpret_steal<py::object>(PyObject_GetAttrString(m.ptr(), "MetaTensor"));
  if (PyType_IsSubtype(o, reinterpret_cast<PyTypeObject *>(t.ptr()))) {
    return kTypeTensor;
  }
  t = py::reinterpret_steal<py::object>(PyObject_GetAttrString(m.ptr(), "Primitive_"));
  if (PyType_IsSubtype(o, reinterpret_cast<PyTypeObject *>(t.ptr()))) {
    return kTypePrimitive;
  }
  t = py::reinterpret_steal<py::object>(PyObject_GetAttrString(m.ptr(), "Cell_"));
  if (PyType_IsSubtype(o, reinterpret_cast<PyTypeObject *>(t.ptr()))) {
    m = py::reinterpret_steal<py::object>(PyImport_GetModule(py::str("mindspore.nn").ptr()));
    t = py::reinterpret_steal<py::object>(PyObject_GetAttrString(m.ptr(), "CellList"));
    if (PyType_IsSubtype(o, reinterpret_cast<PyTypeObject *>(t.ptr()))) {
      return kTypeNNCellList;
    }
    return kTypeCell;
  }
  m = py::reinterpret_steal<py::object>(PyImport_GetModule(py::str("mindspore.common._stub_tensor").ptr()));
  if (m.ptr() == nullptr) {
    PyErr_Clear();
    return kTypeAnyValue;
  }
  t = py::reinterpret_steal<py::object>(PyObject_GetAttrString(m.ptr(), "StubTensor"));
  if (o == reinterpret_cast<PyTypeObject *>(t.ptr())) {
    return kTypeStubTensor;
  }
  return kTypeAnyValue;
}

AObject *AbstractObjectBase::MakeAObject(AObject::Type type, PyObject *o, RecMap *m) {
  py::object h = py::cast<py::object>(o);
  switch (type) {
    case kTypeStubTensor:
    case kTypeTensor:
      return aobject_mem_pool_.New<AbstractTensor>(h, type == kTypeStubTensor);
    case kTypeType:
      return aobject_mem_pool_.New<AbstractType>(h);
    case kTypeString:
    case kTypeNNCellList:
      return aobject_mem_pool_.New<AbstractSequence>(h);
    case kTypeList:
      return aobject_mem_pool_.New<AbstractList>(h, m);
    case kTypeTuple:
      return aobject_mem_pool_.New<AbstractTuple>(h, m);
    case kTypeDict:
      return aobject_mem_pool_.New<AbstractDict>(h, m);
    case kTypeUnknown:
      // throw InferGetPythonException
      return nullptr;  // return unknown object
    default:
      break;
  }
  return aobject_mem_pool_.New<AbstractObject>(type, h);  // return known object
}

AObject *AbstractObjectBase::MakeFunction(std::vector<AObject *> args, py::object globals, int oparg) {
  std::vector<py::object> pyarg;
  for (auto &i : args) {
    py::object arg = i->GetPyObject();
    pyarg.push_back(arg);
  }
  auto iter = pyarg.end() - 1;
  PyObject *qualname = (*iter--).ptr();
  PyObject *codeobj = (*iter--).ptr();
  PyFunctionObject *func =
    reinterpret_cast<PyFunctionObject *>(PyFunction_NewWithQualName(codeobj, globals.ptr(), qualname));
  MS_EXCEPTION_IF_CHECK_FAIL(func, "MAKE_FUNCTION failed");
  if (oparg & 0x08) {
    iter--;
  }
  if (oparg & 0x04) {
    func->func_annotations = (*iter--).inc_ref().ptr();
    MS_EXCEPTION_IF_CHECK_FAIL(func->func_annotations, "must be has python objects, and it is const key map");
  }
  if (oparg & 0x02) {
    func->func_kwdefaults = (*iter--).inc_ref().ptr();
    MS_EXCEPTION_IF_CHECK_FAIL(func->func_kwdefaults, "must be has python objects, and it is const key map");
  }
  if (oparg & 0x01) {
    func->func_defaults = (*iter--).inc_ref().ptr();
    MS_EXCEPTION_IF_CHECK_FAIL(func->func_defaults, "must be has python objects, and it is const tuple");
  }
  AObject *res = AObject::Convert(reinterpret_cast<PyObject *>(func));
  Py_DECREF(func);
  return res;
}

py::object AbstractObjectBase::BuildOperations(const std::vector<py::object> &args, int opcode) {
  PyObject *res = nullptr;
  PyObject **tmp;
  std::vector<PyObject *> arr;
  switch (opcode) {
    case BUILD_SLICE:
      res = PySlice_New(args[0].ptr(), args[1].ptr(), args.size() > 2 ? args[2].ptr() : nullptr);
      break;
    case BUILD_STRING:
      std::transform(args.begin(), args.end(), std::back_inserter(arr), [](const py::object &o) { return o.ptr(); });
      res = _PyUnicode_JoinArray(py::str().ptr(), arr.data(), arr.size());
      break;
    case BUILD_SET:
      res = PySet_New(nullptr);
      (void)std::find_if(args.begin(), args.end(), [&res](const py::object &i) { return PySet_Add(res, i.ptr()); });
      break;
    case BUILD_LIST:
      res = PyList_New(args.size());
      tmp = &PyList_GET_ITEM(res, 0);
      std::for_each(args.begin(), args.end(), [&tmp](const py::object &i) { return *(tmp++) = i.inc_ref().ptr(); });
      break;
    case BUILD_TUPLE:
      res = PyTuple_New(args.size());
      tmp = &PyTuple_GET_ITEM(res, 0);
      std::for_each(args.begin(), args.end(), [&tmp](const py::object &i) { return *(tmp++) = i.inc_ref().ptr(); });
      break;
    case BUILD_CONST_KEY_MAP:
      res = PyDict_New();
      tmp = &PyTuple_GET_ITEM(args.back().ptr(), 0);    // must be tuple, here has a cast check
      (void)std::find_if(args.begin(), args.end() - 1, [&res, &tmp](const py::object &i) {
        return PyDict_SetItem(res, *(tmp++), i.ptr());  // break if err_ocurred
      });
      break;
    case BUILD_MAP:
      res = PyDict_New();
      for (size_t i = 0; !PyErr_Occurred() && i < args.size(); i += 2) {
        PyDict_SetItem(res, args[i].ptr(), args[i + 1].ptr());
      }
      break;
    default:
      break;
  }
  if (PyErr_Occurred()) {
    Py_XDECREF(res);
    MS_LOG(DEBUG) << "build operation failed: " << Utils::GetOpName(opcode);
    PyErr_Clear();
    res = nullptr;
  }
  return py::reinterpret_steal<py::object>(res);
}

AObject *AbstractObjectBase::BuildOperations(const std::vector<AObject *> &inputs, int opcode) {
  bool build_pyobject = true;
  std::vector<py::object> args;
  for (auto i = inputs.begin(); i != inputs.end() && build_pyobject; ++i) {
    args.push_back(((*i) != nullptr) ? (*i)->GetPyObject() : py::object());
    build_pyobject &= args.back().ptr() != nullptr;
  }
  if (build_pyobject) {
    return Convert(BuildOperations(args, opcode));
  }

  AObject *res = nullptr;
  PyObject *keys;
  bool err = false;
  switch (opcode) {
    case BUILD_LIST:
    case BUILD_TUPLE:
      res = MakeAObject(opcode == BUILD_LIST ? kTypeList : kTypeTuple);
      static_cast<AbstractTuple *>(res)->items() = inputs;
      break;
    case BUILD_CONST_KEY_MAP:
      res = MakeAObject(kTypeDict);
      keys = inputs.back()->GetPyObject().ptr();
      err = static_cast<Py_ssize_t>(inputs.size() - 1) != PyTuple_GET_SIZE(keys);
      for (Py_ssize_t i = inputs.size() - 2; !err && i >= 0; --i) {
        err = !static_cast<AbstractDict *>(res)->MapAdd(Convert(PyTuple_GET_ITEM(keys, i)), inputs[i]);
      }
      break;
    case BUILD_MAP:
      res = MakeAObject(kTypeDict);
      for (size_t i = 0; !err && i < inputs.size(); i += 2) {
        err = !static_cast<AbstractDict *>(res)->MapAdd(inputs[i], inputs[i + 1]);
      }
      break;
    case BUILD_STRING:
      res = MakeAObject(kTypeString);
      break;
    case BUILD_SLICE:
      res = MakeAObject(kTypeSlice);
      break;
    case BUILD_SET:
      res = MakeAObject(kTypeSet);
      break;
    default:
      err = true;
      break;
  }
  return err ? Convert(nullptr) : res;
}

AObject *AbstractObjectBase::MergeOperations(AObject *container, std::vector<AObject *> args, int opcode) {
  Type type = container ? container->GetPtrRealType() : kTypeUnknown;
  bool success = false;
  switch (opcode) {
    case LIST_EXTEND:
      success = type == kTypeList && (static_cast<AbstractList *>(container))->ListExtend(args[0]);
      break;
    case LIST_APPEND:
      success = type == kTypeList && (static_cast<AbstractList *>(container))->ListAppend(args[0]);
      break;
    case DICT_MERGE:
      success = type == kTypeDict && (static_cast<AbstractDict *>(container))->DictMerge(args[0]);
      break;
    case DICT_UPDATE:
      success = type == kTypeDict && (static_cast<AbstractDict *>(container))->DictUpdate(args[0]);
      break;
    case MAP_ADD:
      success = type == kTypeDict && (static_cast<AbstractDict *>(container))->MapAdd(args[0], args[1]);
      break;
    case SET_UPDATE:
    case SET_ADD: {
      py::object s = container->GetPyObject();
      py::object i = args[0]->GetPyObject();
      if (s.ptr() == nullptr || i.ptr() == nullptr) {
        break;
      }
      success = opcode == SET_UPDATE ? _PySet_Update(s.ptr(), i.ptr()) : PySet_Add(s.ptr(), i.ptr());
      PyErr_Clear();
      break;
    }
    default:
      break;
  }
  if (!success) {
    return Convert(nullptr);
  }
  return container;
}

AObject *AbstractObject::GetIter() const {
  if (this->GetType() == kTypeAnyValue) {
    return MakeAObject(kTypeAnyValue);
  }
  if (value_.ptr() == nullptr) {
    return Convert(nullptr);
  }
  PyObject *iter = PyObject_GetIter(value_.ptr());
  CHECK_PYTHON_EXCEPTION(iter);
  AObject *res = Convert(iter);
  Py_XDECREF(iter);
  return res;
}

AObject *AbstractObject::GetAttr(const std::string &name) {
  FIND_MAP_CACHE(attrs_, name);
  PyObject *attr = nullptr;
  if (value_.ptr() != nullptr) {
    PRINT_IF_HAS_USER_DEFINED_HOOK(value_.ptr(), __getattr__);
    PRINT_IF_HAS_USER_DEFINED_HOOK(value_.ptr(), __getattribute__);
#ifdef DEBUG
    PyObject *tmp = PyObject_GetAttrString(reinterpret_cast<PyObject *>(Py_TYPE(value_.ptr())), name.c_str());
    if (tmp) {  // is user defined descriptor ?
      PRINT_IF_HAS_USER_DEFINED_HOOK(tmp, __get__);
    } else {
      PyErr_Clear();
    }
    Py_XDECREF(tmp);
#endif
    attr = PyObject_GetAttrString(value_.ptr(), name.c_str());
    CHECK_PYTHON_EXCEPTION(attr);
  }
  AObject *res = Convert(attr);
  attrs_[name] = res;
  Py_XDECREF(attr);
  return res;
}

bool AbstractObject::SetAttr(const std::string &n, AObject *v) {
  attrs_[n] = v;
  return true;
}

AObject *AbstractSequence::GetItem(AObject *k) {
  PyObject *s = value_.ptr();
  PyObject *i = k ? k->GetPyObject().ptr() : nullptr;
  PyObject *t = nullptr;
  if (s != nullptr && i != nullptr) {
    PRINT_IF_HAS_USER_DEFINED_HOOK(value_.ptr(), __getitem__);
    t = PyObject_GetItem(s, i);
    CHECK_PYTHON_EXCEPTION(t);
  }
  AObject *res = Convert(t);
  Py_XDECREF(t);
  return res;
}

AObject *AbstractObject::UnaryValue(int op) const {
  PyObject *res = nullptr;
  switch (op) {
    case UNARY_POSITIVE:
      res = PyNumber_Positive(value_.ptr());
      break;
    case UNARY_NEGATIVE:
      res = PyNumber_Negative(value_.ptr());
      break;
    case UNARY_INVERT:
      res = PyNumber_Invert(value_.ptr());
      break;
    case UNARY_NOT: {
      int err = PyObject_IsTrue(value_.ptr());
      res = err > 0 ? Py_False : (err == 0 ? Py_True : nullptr);
      break;
    }
    default:
      break;
  }
  CHECK_PYTHON_EXCEPTION(res);
  AObject *ret = Convert(res);
  Py_XDECREF(res);
  return ret;
}

AObject *AbstractObject::Unary(int op) const {
  if (this->GetType() == kTypeAnyValue) {
    return MakeAObject(kTypeAnyValue);
  }
  if (value_.ptr() != nullptr) {
    return UnaryValue(op);
  }
  Type res_type = kTypeAnyValue;
  Type type = this->GetType();
  switch (op) {
    case UNARY_POSITIVE:
    case UNARY_NEGATIVE:
    case UNARY_INVERT:
      if (type == kTypeBool || type == kTypeInt) {
        res_type = kTypeInt;
      } else if (type == kTypeFloat) {
        res_type = kTypeFloat;
      }
      break;
    case UNARY_NOT: {
      bool is_num = type == kTypeBool || type == kTypeInt || type == kTypeFloat;
      if (is_num || type == kTypeList || type == kTypeTuple || type == kTypeDict) {
        res_type = kTypeBool;
      }
      break;
    }
    default:
      break;
  }
  return MakeAObject(res_type);
}

static PyObject *BinaryPow(PyObject *base, PyObject *exp) { return PyNumber_Power(base, exp, Py_None); }
static PyObject *InplacePow(PyObject *base, PyObject *exp) { return PyNumber_InPlacePower(base, exp, Py_None); }

static AObject::Type BinaryIntOp(AObject::Type l, AObject::Type r) {
  AObject::Type type = AObject::kTypeAnyValue;
  switch (l) {
    case AObject::kTypeInt:
    case AObject::kTypeBool:
      if (r == AObject::kTypeInt || r == AObject::kTypeBool) {
        type = AObject::kTypeInt;
      }
      break;
    default:
      break;
  }
  return type;
}

// operator '&', '^', '|'
static AObject::Type NumberLogic(AObject::Type l, AObject::Type r) {
  AObject::Type type = AObject::kTypeAnyValue;
  if (l == AObject::kTypeBool) {
    if (r == AObject::kTypeInt || r == AObject::kTypeBool) {
      type = r;
    }
  } else {
    type = BinaryIntOp(l, r);
  }
  return type;
}

// operator '+', '-', '*', '/', '%', '**', '//'
static AObject::Type NumberArithmetic(AObject::Type l, AObject::Type r) {
  AObject::Type type = AObject::kTypeAnyValue;
  if (l == AObject::kTypeFloat || r == AObject::kTypeFloat) {
    if (l == AObject::kTypeInt || l == AObject::kTypeBool || r == AObject::kTypeInt || r == AObject::kTypeBool) {
      type = AObject::kTypeFloat;
    }
  } else {
    type = BinaryIntOp(l, r);
  }
  return type;
}

static AObject::Type BinaryAdd(AObject::Type l, AObject::Type r) {
  AObject::Type type = AObject::kTypeAnyValue;
  switch (l) {
    case AObject::kTypeTuple:
    case AObject::kTypeList:
    case AObject::kTypeString:
      if (r == l) {
        type = l;
      }
      break;
    default:
      type = NumberArithmetic(l, r);
      break;
  }
  return type;
}

static AObject::Type BinaryInferDefault(AObject::Type, AObject::Type) { return AObject::kTypeAnyValue; }

static AObject *BinaryIs(AObject *l, AObject *r) {
  PyObject *o = l->GetPyObject().ptr();
  PyObject *c = r->GetPyObject().ptr();
  auto end = const_object_type_map.end();
  if (const_object_type_map.find(o) != end && const_object_type_map.find(c) != end) {
    return AObject::Convert(o == c ? Py_True : Py_False);
  }
  return AObject::MakeAObject(AObject::kTypeBool);
}

static AObject *BinaryContains(AObject *l, AObject *r) {
  PyObject *o = l->GetPyObject().ptr();
  PyObject *c = r->GetPyObject().ptr();
  if (c == nullptr || o == nullptr || l->GetType() == AObject::kTypeAnyValue) {
    return AObject::MakeAObject(AObject::kTypeBool);
  }
  int res = PySequence_Contains(c, o);
  CHECK_PYTHON_EXCEPTION(res < 0 ? nullptr : Py_True);
  return AObject::Convert(res ? Py_True : Py_False);
}

using InferBinaryFunc = AObject *(*)(AObject *, AObject *);
using InferBinaryTypeFunc = AObject::Type (*)(AObject::Type, AObject::Type);

template <binaryfunc pyfunc, InferBinaryTypeFunc type_infer>
AObject *InferBinary(AObject *a, AObject *b) {
  PyObject *l = a->GetPyObject().ptr();
  PyObject *r = b->GetPyObject().ptr();
  if (a->GetType() == AObject::kTypeAnyValue || b->GetType() == AObject::kTypeAnyValue) {
    return AObject::MakeAObject(AObject::kTypeAnyValue);
  }
  if (l == nullptr || r == nullptr) {
    return AObject::MakeAObject(type_infer(a->GetType(), b->GetType()));
  }
  PyObject *o = pyfunc(l, r);
  CHECK_PYTHON_EXCEPTION(o);
  AObject *res = AObject::Convert(o);
  Py_XDECREF(o);
  return res;
}

// the inpalce binary operations of known type don't modify original python object
// list, tuple, dict already override binary
static std::unordered_map<int, InferBinaryFunc> infer_binary_func = {
  {BINARY_MATRIX_MULTIPLY, InferBinary<PyNumber_MatrixMultiply, BinaryInferDefault>},          // '@'
  {INPLACE_MATRIX_MULTIPLY, InferBinary<PyNumber_InPlaceMatrixMultiply, BinaryInferDefault>},  // '@='
  {BINARY_POWER, InferBinary<BinaryPow, NumberArithmetic>},                                    // '**'
  {INPLACE_POWER, InferBinary<InplacePow, NumberArithmetic>},                                  // '**='
  {BINARY_MULTIPLY, InferBinary<PyNumber_Multiply, NumberArithmetic>},                         // '*'
  {INPLACE_MULTIPLY, InferBinary<PyNumber_InPlaceMultiply, NumberArithmetic>},                 // '*='
  {BINARY_MODULO, InferBinary<PyNumber_Remainder, NumberArithmetic>},                          // '%'
  {INPLACE_MODULO, InferBinary<PyNumber_InPlaceRemainder, NumberArithmetic>},                  // '%='
  {BINARY_ADD, InferBinary<PyNumber_Add, BinaryAdd>},
  {INPLACE_ADD, InferBinary<PyNumber_InPlaceAdd, BinaryAdd>},
  {BINARY_SUBTRACT, InferBinary<PyNumber_Subtract, NumberArithmetic>},
  {INPLACE_SUBTRACT, InferBinary<PyNumber_InPlaceSubtract, NumberArithmetic>},
  {BINARY_FLOOR_DIVIDE, InferBinary<PyNumber_FloorDivide, NumberArithmetic>},          // '//'
  {INPLACE_FLOOR_DIVIDE, InferBinary<PyNumber_InPlaceFloorDivide, NumberArithmetic>},  // '//='
  {BINARY_TRUE_DIVIDE, InferBinary<PyNumber_TrueDivide, NumberArithmetic>},
  {INPLACE_TRUE_DIVIDE, InferBinary<PyNumber_InPlaceTrueDivide, NumberArithmetic>},
  {BINARY_LSHIFT, InferBinary<PyNumber_Lshift, BinaryIntOp>},
  {INPLACE_LSHIFT, InferBinary<PyNumber_InPlaceLshift, BinaryIntOp>},
  {BINARY_RSHIFT, InferBinary<PyNumber_Rshift, BinaryIntOp>},
  {INPLACE_RSHIFT, InferBinary<PyNumber_InPlaceRshift, BinaryIntOp>},
  {BINARY_AND, InferBinary<PyNumber_And, NumberLogic>},
  {INPLACE_AND, InferBinary<PyNumber_InPlaceAnd, NumberLogic>},
  {BINARY_XOR, InferBinary<PyNumber_Xor, NumberLogic>},
  {INPLACE_XOR, InferBinary<PyNumber_InPlaceXor, NumberLogic>},
  {BINARY_OR, InferBinary<PyNumber_Or, NumberLogic>},
  {INPLACE_OR, InferBinary<PyNumber_InPlaceOr, NumberLogic>},
  {CONTAINS_OP, BinaryContains},
  {IS_OP, BinaryIs}};

AObject *AbstractObject::Binary(AObject *other, int op) {
  if (other == nullptr) {
    return Convert(nullptr);
  }
  auto iter = infer_binary_func.find(op);
  return iter == infer_binary_func.end() ? Convert(nullptr) : iter->second(this, other);
}

// TODO(30316449): remove to utils
// return tuple args, dict kwargs
static std::pair<py::object, py::object> CollectArgs(const std::vector<py::object> &args, int opcode) {
  switch (opcode) {
    case CALL_FUNCTION:
    case CALL_METHOD: {
      py::tuple pos_args(args.size());
      for (auto i = 0; i < static_cast<int>(args.size()); ++i) {
        PyTuple_SET_ITEM(pos_args.ptr(), i, args[i].inc_ref().ptr());
      }
      return {pos_args, py::object()};
    }
    case CALL_FUNCTION_EX:
      return {args[0], args.size() > 1 ? args[1] : py::object()};
    case CALL_FUNCTION_KW: {
      MS_EXCEPTION_IF_CHECK_FAIL(PyTuple_Check(args.back().ptr()), "parameter not match opcode");
      py::object keys = args.back();
      int kwsize = PyTuple_GET_SIZE(keys.ptr());
      py::object kwargs;
      if (kwsize != 0) {
        kwargs = py::dict();
      }
      int pos = args.size() - 2;
      for (int i = 0; i < kwsize; ++i) {
        PyDict_SetItem(kwargs.ptr(), PyTuple_GET_ITEM(keys.ptr(), i), args[pos].ptr());
        --pos;
      }
      MS_EXCEPTION_IF_CHECK_FAIL(pos + 1 + kwsize + 1 == static_cast<int>(args.size()), "parameter not match opcode");
      py::object pos_args = py::tuple(pos + 1);
      for (int i = 0; i <= pos; ++i) {
        PyTuple_SET_ITEM(pos_args.ptr(), i, args[i].inc_ref().ptr());
      }
      return {pos_args, kwargs};
    }
    default:
      break;
  }
  return {py::object(), py::object()};
}

AObject *AbstractType::BuildAbstractInstance(const std::vector<AObject *> &args, int opcode) {
  Type type = kTypeAnyValue;
  AbstractTuple *res;
  switch (type_type_) {
    case kTypeList:
    case kTypeTuple:
      res = static_cast<AbstractTuple *>(MakeAObject(type_type_));
      if (args[0] != nullptr && (args[0]->GetPtrRealType() == kTypeTuple || args[0]->GetPtrRealType() == kTypeList)) {
        res->items() = static_cast<AbstractTuple *>(args[0])->items();
        return res;
      }
      return Convert(nullptr);  // maybe has python exception
    case kTypeBool:
      type = args[0] ? args[0]->GetPtrRealType() : kTypeAnyValue;
      if (type == kTypeList || type == kTypeTuple) {
        return Convert(static_cast<AbstractTuple *>(args[0])->items().size() ? Py_True : Py_False);
      }
      if (type == kTypeDict) {
        return Convert(static_cast<AbstractDict *>(args[0])->size() ? Py_True : Py_False);
      }
    case kTypeInt:
    case kTypeFloat:
    case kTypeString:
    case kTypeTensor:
    case kTypeType:
      return MakeAObject(type_type_);
    default:
      break;
  }
  return aobject_mem_pool_.New<AbstractInstance>(this);
}

// this function call object without error
py::object AbstractType::BuildInstance(const std::vector<py::object> &args, int opcode) {
  if (value_.ptr() == nullptr) {
    MS_LOG(DEBUG) << "create instance failed, unkonw class";
    return py::object();
  }
  MS_LOG(DEBUG) << "create the instance of " << std::string(py::str(value_.ptr()));
  for (auto &i : args) {
    if (i.ptr() == nullptr) {
      MS_LOG(DEBUG) << "create the instance failed, has unkonw arguments";
      return py::object();
    }
  }
  auto pyargs = CollectArgs(args, opcode);
  if (pyargs.first.ptr() == nullptr) {
    MS_LOG(DEBUG) << "create the instance failed, unkonw opcode";
    return py::object();
  }
  PyObject *t = PyObject_Call(value_.ptr(), pyargs.first.ptr(), pyargs.second.ptr());
  if (PyErr_Occurred()) {
    PyObject *et, *ev, *tb;
    PyErr_Fetch(&et, &ev, &tb);
    MS_LOG(DEBUG) << "create the instance failed " << std::string(py::str(ev));
    PyErr_Clear();
  }
  return py::reinterpret_steal<py::object>(t);
}

AObject *AbstractTuple::Binary(AObject *o, int op) {
  if (o == nullptr || this->GetType() != o->GetType()) {
    return Convert(nullptr);
  }
  if (op == BINARY_ADD || (this->GetType() == kTypeTuple && op == INPLACE_ADD)) {
    AbstractTuple *ret = static_cast<AbstractTuple *>(MakeAObject(this->GetType()));
    AbstractTuple *lst = static_cast<AbstractTuple *>(o);
    std::copy(items_.begin(), items_.end(), std::back_inserter(ret->items_));
    std::copy(lst->items_.begin(), lst->items_.end(), std::back_inserter(ret->items_));
    return ret;
  }
  if (op == INPLACE_ADD) {
    AbstractTuple *lst = static_cast<AbstractTuple *>(o);
    std::copy(lst->items_.begin(), lst->items_.end(), std::back_inserter(items_));
    // TODO(30316449): concat PyListObject
    cache_ = py::object();
    return this;
  }
  if (op == CONTAINS_OP) {
    return Convert(py::bool_(std::find(items_.begin(), items_.end(), o) != std::end(items_)));
  }
  if (op == IS_OP) {
    return MakeAObject(kTypeBool);
  }
  return Convert(nullptr);
}

AObject *AbstractTuple::Unary(int op) const {
  if (op != UNARY_NOT) {
    return Convert(nullptr);
  }
  return Convert(items_.size() > 0 ? Py_True : Py_False);
}

#define RECURSION_CONVERT(iter_expr, get_expr, set_expr, item)   \
  RecMap holder;                                                 \
  if (rec == nullptr) {                                          \
    rec = &holder;                                               \
  }                                                              \
  (*rec)[seq.ptr()] = this;                                      \
  AObject *aobject = nullptr;                                    \
  PyObject *item = nullptr;                                      \
  iter_expr {                                                    \
    get_expr;                                                    \
    auto iter = rec->find(item);                                 \
    if (iter != rec->end()) {                                    \
      aobject = iter->second;                                    \
    } else {                                                     \
      Type t = GetPyType(item);                                  \
      if (t == kTypeList || t == kTypeTuple || t == kTypeDict) { \
        aobject = MakeAObject(t, item, rec);                     \
      } else {                                                   \
        aobject = Convert(item);                                 \
      }                                                          \
    }                                                            \
    set_expr;                                                    \
  }

AbstractTuple::AbstractTuple(Type type, py::object seq, RecMap *rec)
    : AbstractObjectBase(type), cache_(seq), ms_support_(-1) {
  if (!seq.ptr()) {
    return;
  }
  MS_EXCEPTION_IF_CHECK_FAIL(GetPyType(seq.ptr()) == type, std::string("convert ") + GetTypeDesc(type) + " but got " +
                                                             GetTypeDesc(GetPyType(seq.ptr())));
  PyObject *o = seq.ptr();
  Py_ssize_t siz = Py_SIZE(seq.ptr());
  items_.resize(siz);

#define ITER_EXPR for (int i = 0; i < siz; ++i)
#define GET_EXPR (item = (type == kTypeList) ? PyList_GET_ITEM(o, i) : PyTuple_GET_ITEM(o, i))
#define SET_EXPR items_[i] = aobject
  RECURSION_CONVERT(ITER_EXPR, GET_EXPR, SET_EXPR, item);
#undef ITER_EXPR
#undef GET_EXPR
#undef SET_EXPR
}

AbstractDict::AbstractDict(Type type, py::object seq, RecMap *rec)
    : AbstractObjectBase(type), cache_(seq), dict_(py::dict()), ms_support_(-1), modify_(0) {
  if (!seq.ptr()) {
    return;
  }
  MS_EXCEPTION_IF_CHECK_FAIL(GetPyType(seq.ptr()) == type, std::string("convert ") + GetTypeDesc(type) + ", but got " +
                                                             GetTypeDesc(GetPyType(seq.ptr())));
  PyObject *m = dict_.ptr();
  PyObject *k;
  Py_ssize_t p = 0;

#define ITER_EXPR while (PyDict_Next(seq.ptr(), &p, &k, &item))
#define GET_EXPR PRINT_IF_HAS_USER_DEFINED_HOOK(k, __hash__)
#define SET_EXPR PyDict_SetItem(m, k, ConvertValue(aobject).ptr())
  RECURSION_CONVERT(ITER_EXPR, GET_EXPR, SET_EXPR, item);
#undef ITER_EXPR
#undef SET_EXPR
#undef GET_EXPR
}

#undef RECURSION_CONVERT

#define MS_SUPPORT_CHECK()                                     \
  if (ms_support_ != -1) {                                     \
    return ms_support_;                                        \
  }                                                            \
  ms_support_ = false;                                         \
  for (auto i : *this) {                                       \
    if (!i) {                                                  \
      return false;                                            \
    }                                                          \
    Type t = i->GetType();                                     \
    if (t == kTypeList || t == kTypeTuple || t == kTypeDict) { \
      return false;                                            \
    }                                                          \
    if (!i->IsMindSporeSupportedType()) {                      \
      return false;                                            \
    }                                                          \
  }                                                            \
  ms_support_ = true;                                          \
  return true;

bool AbstractTuple::IsMindSporeSupportedType() {
  if (this->GetType() == kTypeList) {
    return false;
  }
  MS_SUPPORT_CHECK();
}

bool AbstractDict::IsMindSporeSupportedType() {
  // MS_SUPPORT_CHECK();
  return false;
}

#undef MS_SUPPORT_CHECK

// NOTE: this macro not convert user-defined index to int
#define GET_INDEX(k, size)                                  \
  int64_t index = 0;                                        \
  {                                                         \
    int of = 1;                                             \
    PyObject *pyint = k ? k->GetPyObject().ptr() : nullptr; \
    if (pyint && k->GetType() == kTypeInt) {                \
      index = PyLong_AsLongLongAndOverflow(pyint, &of);     \
    }                                                       \
    if (of || index < -size || index >= size) {             \
      return 0;                                             \
    }                                                       \
    index = index < 0 ? (size + index) : index;             \
  }

bool AbstractList::SetItem(AObject *k, AObject *v) {
  MarkModify();
  int64_t size = items_.size();
  GET_INDEX(k, size);
  items_[index] = v;
  return true;
}

AObject *AbstractTuple::GetItem(AObject *k) {
  if (k == nullptr || k->GetPyObject().ptr() == nullptr) {
    return Convert(nullptr);
  }
  if (k->GetType() == kTypeSlice) {
    PyObject *sub = PyObject_GetItem(this->GetPyObject().ptr(), k->GetPyObject().ptr());
    AObject *res = Convert(sub);
    Py_DECREF(sub);
    return res;
  }
  int64_t size = items_.size();
  GET_INDEX(k, size);
  return items_[index];
}

#undef GET_INDEX

AObject *AbstractTuple::GetAttr(const std::string &name) {
  py::object list = (type_ == kTypeList) ? (py::object)py::list() : py::tuple();
  PyObject *attr = PyObject_GetAttrString(list.ptr(), name.c_str());
  CHECK_PYTHON_EXCEPTION(attr);
  AObject *res = Convert(attr);
  Py_XDECREF(attr);
  return res;
}

AObject *AbstractDict::Unary(int op) const {
  if (op != UNARY_NOT) {
    return Convert(nullptr);
  }
  return Convert(PyDict_Size(dict_.ptr()) > 0 ? Py_True : Py_False);
}

AObject *AbstractDict::GetAttr(const std::string &name) {
  PyObject *attr = PyObject_GetAttrString(py::dict().ptr(), name.c_str());
  CHECK_PYTHON_EXCEPTION(attr);
  AObject *res = Convert(attr);
  Py_XDECREF(attr);
  return res;
}

bool AbstractDict::SetItem(AObject *k, AObject *v) {
  MarkModify();
  PyObject *key = k ? k->GetPyObject().ptr() : nullptr;
  if (key == nullptr) {
    modify_ = -1;  // infer fail
    return false;
  }
  PRINT_IF_HAS_USER_DEFINED_HOOK(key, __hash__);
  py::object item = ConvertValue(v);
  if (PyDict_SetItem(dict_.ptr(), key, item.ptr()) < 0) {
    PyErr_Clear();  // unhashable key
    modify_ = -1;   // infer fail
    return false;
  }
  return true;
}

AObject *AbstractDict::GetItem(AObject *k) {
  PyObject *key = k ? k->GetPyObject().ptr() : nullptr;
  if (key == nullptr) {
    return Convert(nullptr);
  }
  PRINT_IF_HAS_USER_DEFINED_HOOK(key, __hash__);
  return ConvertValue(PyDict_GetItem(dict_.ptr(), key));
}

bool AbstractDict::DictMerge(AObject *o) {
  MarkModify();
  if (o == nullptr || PyDict_Merge(dict_.ptr(), static_cast<AbstractDict *>(o)->dict_.ptr(), 0)) {
    PyErr_Clear();
    modify_ = -1;  // infer fail
    return false;
  }
  return true;
}

bool AbstractDict::DictUpdate(AObject *o) {
  MarkModify();
  if (o == nullptr || PyDict_Merge(dict_.ptr(), static_cast<AbstractDict *>(o)->dict_.ptr(), 1)) {
    PyErr_Clear();
    modify_ = -1;  // infer fail
    return false;
  }
  return true;
}

bool AbstractList::ListAppend(AObject *item) {
  MarkModify();
  items_.push_back(item);
  return true;
}

bool AbstractList::ListExtend(AObject *l) {
  MarkModify();
  if (l == nullptr || (l->GetPtrRealType() != kTypeTuple && l->GetPtrRealType() != kTypeList)) {
    modify_ = -1;  // infer fail
    return false;
  }
  auto &i = static_cast<AbstractTuple *>(l)->items();
  std::copy(i.begin(), i.end(), std::back_inserter(items_));
  return true;
}

AbstractTuple *AbstractList::ListToTuple() {
  py::object tuple = GetPyObject();
  if (tuple.ptr()) {
    tuple = py::reinterpret_steal<py::object>(PyList_AsTuple(tuple.ptr()));
  }
  AbstractTuple *res = static_cast<AbstractTuple *>(MakeAObject(kTypeTuple, tuple.ptr()));
  if (tuple.ptr() == nullptr) {
    std::copy(items_.begin(), items_.end(), std::back_inserter(res->items()));
  }
  return res;
}

py::object AbstractList::GetPyObject() {
  if (modify_ == 0) {
    return cache_;
  }
  if (modify_ < 0) {
    return py::object();
  }
  modify_ = 0;
  cache_ = py::list(items_.size());
  for (size_t i = 0; i < items_.size(); ++i) {
    py::object item;
    if (items_[i] == nullptr || (item = items_[i]->GetPyObject()).ptr() == nullptr) {
      cache_ = py::object();
      modify_ = -1;
      break;
    }
    PyList_SET_ITEM(cache_.ptr(), i, item.inc_ref().ptr());
  }
  return cache_;
}

py::object AbstractDict::GetPyObject() {
  if (modify_ == 0) {
    return cache_;
  }
  if (modify_ < 0) {
    return py::object();
  }
  modify_ = 0;
  cache_ = py::dict();
  PyObject *k, *v;
  Py_ssize_t p = 0;
  while (PyDict_Next(dict(), &p, &k, &v)) {
    AObject *i = ConvertValue(v);
    py::object item;
    if (i == nullptr || (item = i->GetPyObject()).ptr() == nullptr) {
      cache_ = py::object();
      modify_ = -1;
      break;
    }
    PyDict_SetItem(cache_.ptr(), k, item.ptr());
  }
  return cache_;
}

AObject *AbstractInstance::GetAttr(const std::string &name) {
  FIND_MAP_CACHE(attrs_, name);
  AObject *attr = tp_->GetAttr(name);
  if (attr && attr->GetType() == kTypeFunction) {
    // BUGS: here maybe got @staticmethod, no __self__ member
    PyObject *meth = PyMethod_New(attr->GetPyObject().ptr(), Py_None);
    AObject *m = Convert(meth);
    m->SetAttr("__self__", this);
    m->SetAttr("__func__", attr);
    Py_XDECREF(meth);
    attr = m;
  } else {
    attr = Convert(nullptr);
  }
  attrs_[name] = attr;
  return attr;
}

py::object AbstractTensor::GetPyObject() {
  if (!is_stub_) {
    return value_;
  }
  std::string attr_key = "tensor";
  auto iter = attrs_.find(attr_key);
  if (iter != attrs_.end()) {
    return iter->second->GetPyObject();
  }
  PyObject *res = PyObject_GetAttrString(value_.ptr(), attr_key.c_str());
  if (res != nullptr && res != Py_None) {
    attrs_[attr_key] = AObject::Convert(res);
    return py::reinterpret_steal<py::object>(res);
  }
  if (res == nullptr) {
    PyErr_Clear();
  } else {
    Py_DECREF(res);
  }
  PyObject *meth = PyObject_GetAttrString(value_.ptr(), "stub_sync");
  MS_EXCEPTION_IF_CHECK_FAIL(meth && PyMethod_Check(meth), "check value");
  res = PyObject_Call(meth, py::tuple().ptr(), nullptr);
  Py_DECREF(meth);
  CHECK_PYTHON_EXCEPTION(res);
  attrs_[attr_key] = AObject::Convert(res);
  return py::reinterpret_steal<py::object>(res);
}
}  // namespace graph
}  // namespace jit
}  // namespace mindspore

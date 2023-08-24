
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
#include "pipeline/jit/graph_jit/graph_capture/special_func_infer.h"
#include <string>
#include <unordered_map>
#include <vector>
#include "pybind_api/ir/primitive_py.h"
#include "pipeline/jit/graph_jit/common.h"
#include "pipeline/jit/graph_jit/external.h"
#include "pipeline/jit/graph_jit/graph_capture/graph_build.h"
#include "pipeline/jit/graph_jit/graph_guard/infer.h"

namespace mindspore {
namespace jit {
namespace graph {
using CheckFunc = bool (*)(const py::object &);
using InferFunc = bool (*)(CallNode *);
struct SpecialAction {
  CheckFunc check;
  InferFunc infer;
};

// ------------------------------builtins functions--------------------------------
static constexpr const char *kBuiltinNameLen = "len";                // call __len__
static constexpr const char *kBuiltinNameAbs = "abs";                // call __abs__
static constexpr const char *kBuiltinNameAll = "all";                // for each value in the iterable. call __bool__
static constexpr const char *kBuiltinNameAny = "any";                // for each value in the iterable. call __bool__
static constexpr const char *kBuiltinNameHash = "hash";              // call __hash__
static constexpr const char *kBuiltinNameIsinstance = "isinstance";  // call __instancecheck__
static constexpr const char *kBuiltinNameIssubclass = "issubclass";  // call __subclasscheck__

static constexpr const char *kBuiltinNameId = "id";              // no side effects
static constexpr const char *kBuiltinNameOrd = "ord";            // convert char to int. no side effect
static constexpr const char *kBuiltinNameGlobals = "globals";    // global variables. no side effects
static constexpr const char *kBuiltinNameCallable = "callable";  // no side effects

static constexpr const char *kBuiltinNameGetattr = "getattr";  // call __getattr__, or __getattribute__
static constexpr const char *kBuiltinNameHasattr = "hasattr";  // call __getattr__, or __getattribute__

/**
 * TODO(30316449): support these builtin function
 * delattr
 * setattr
 * "max";     // for each value, call compare method __ge__, __le__, ...
 * "min";     // for each value, call compare method __ge__, __le__, ...
 * "sum";     // for each value, call __add__
 * "pow";     // call __pow__
 * "dir";     // call __dir__
 * "iter";    // call __iter__
 * "next";    // call __next__
 * "bin";     // call __index__
 * "hex";     // call __index__
 * "oct";     // call __index__
 * "chr";     // call __index__, or __int__
 * "ascii";   // call __repr__
 * "repr";    // call __repr__
 * "divmod";  // call __divmod__
 * "format";  // Return value.__format__(format_spec)
 * "locals";  // locals dictionary. no side effects
 */
// ------------------------------builtins functions--------------------------------

// ------------------------------mindspore functions-------------------------------
static constexpr const char *kMindsporeNameGetCachePrim = "_get_cache_prim";
static constexpr const char *kMindsporeNameGradOperation = "GradOperation_";
static constexpr const char *kMindsporeNamePrimitive = "Primitive_";
// ------------------------------mindspore functions-------------------------------

bool check__get_cache_prim(const py::object &f) {
  py::object m = py::reinterpret_steal<py::object>(PyImport_GetModule(py::str("mindspore.ops._primitive_cache").ptr()));
  if (!m.ptr()) {
    return false;
  }
  py::object t = py::reinterpret_steal<py::object>(PyObject_GetAttrString(m.ptr(), kMindsporeNameGetCachePrim));
  return t.ptr() == f.ptr();
}

bool infer__get_cache_prim(CallNode *n) {
  Graph *g = n->getSubGraph();
  n->setVobj(n->input(1)->getVobj());
  g->setRetVal(n->input(1));

  // extract operation
  auto &alloc = g->allocator();
  AbstractNodeList b = {nullptr, nullptr};
  b.push_back(alloc.NewInstrNode(ROT_TWO, 0));
  b.push_back(alloc.NewInstrNode(POP_TOP, 0));
  n->setExtraOper(reinterpret_cast<InstrNode *>(b.head()));
  return true;
}

static bool builtins_module_check(PyObject *m) {
  return m && PyModule_Check(m) && !strcmp(PyModule_GetName(m), "builtins");
}

static bool check_builtin_cfunc(const py::object &f) {
  if (!PyCFunction_Check(f.ptr())) {
    return false;
  }
  return builtins_module_check(reinterpret_cast<PyCFunctionObject *>(f.ptr())->m_self);
}

bool infer_builtin_len(CallNode *n) {
  auto g = n->getSubGraph();
  n->setSubGraph(nullptr);
  n->setVobj(AObject::MakeAObject(AObject::kTypeInt));
  AObject *arg = n->input(1)->getVobj();
  if (!arg) {
    return false;
  }
  Py_ssize_t siz = 0;
  switch (arg->GetPtrRealType()) {
    case AObject::kTypeTuple:
    case AObject::kTypeList:
      siz = static_cast<AbstractTuple *>(arg)->items().size();
      break;
    case AObject::kTypeDict:
      siz = PyDict_Size(static_cast<AbstractDict *>(arg)->dict());
      break;
    default:
      if (!arg->GetPyObject().ptr()) {
        return false;
      }
      siz = PyObject_Size(arg->GetPyObject().ptr());
      break;
  }
  if (siz < 0) {
    PyErr_Clear();
    return false;
  }
  AObject *res = AObject::Convert(py::int_(siz));
  n->setVobj(res);
  if (g->GuardValueNode(n)) {
    n->setSubGraph(g);
    auto &alloc = g->allocator();
    auto retVal = alloc.NewValueNode(res, LOAD_CONST, -1, {});
    retVal->setGraph(n->GetGraph());
    g->addInstr(retVal);
    g->setRetVal(retVal);
    n->setInlineReason(kInline);

    AbstractNodeList b = {nullptr, nullptr};
    b.push_back(n->GetGraph()->allocator().NewInstrNode(POP_TOP, 0));
    b.push_back(n->GetGraph()->allocator().NewInstrNode(POP_TOP, 0));
    n->setExtraOper(reinterpret_cast<InstrNode *>(b.head()));
    return true;
  }
  return false;
}

bool infer_builtin_getattr(CallNode *call_node) {
  call_node->setSubGraph(nullptr);
  ValueNode *load_name = call_node->input(2);
  PyObject *pyname = load_name->getVobj()->GetPyObject().ptr();
  if (!pyname || !PyUnicode_Check(pyname)) {
    // has a python exceptions, do nothing
    return false;
  }
  const char *name = PyUnicode_AsUTF8(pyname);
  AObject *attr = call_node->input(1)->get_attr(name);
  call_node->setVobj(attr);
  return false;
}

static inline bool InferBuiltinOneArg(CallNode *call_node, PyCFunction cpython_func) {
  auto &arg = call_node->input(1)->getVobj();
  if (arg->GetPyObject().ptr() && arg->GetType() != AObject::kTypeUnknown) {
    py::object res = py::reinterpret_steal<py::object>(cpython_func(nullptr, arg->GetPyObject().ptr()));
    call_node->setVobj(AObject::Convert(res));
    PyErr_Clear();
  }
  call_node->setSubGraph(nullptr);
  return false;
}

#define DECLEAR_BUILTIN_CFUNCTION(func_name, var_name)                   \
  static PyCFunction var_name = nullptr;                                 \
  if (!var_name) {                                                       \
    PyObject *p = PyDict_GetItemString(PyEval_GetBuiltins(), func_name); \
    MS_ASSERT(p &&PyCFunction_Check(p));                                 \
    var_name = PyCFunction_GET_FUNCTION(p);                              \
  }

#define DECLEAR_INFER_BUILTIN_ONE_ARG(func_name)        \
  [](CallNode *n) {                                     \
    DECLEAR_BUILTIN_CFUNCTION(func_name, cpython_func); \
    return InferBuiltinOneArg(n, cpython_func);         \
  }

template <AObject::Type type>
bool SetCallResType(CallNode *call_node) {
  call_node->setVobj(AObject::MakeAObject(type));
  call_node->setSubGraph(nullptr);
  return false;
}

bool InferBuiltinGlobals(CallNode *call_node) {
  py::object global = call_node->GetGraph()->GetGlobals();
  AObject *res = AObject::Convert(global);
  const char *key = "globals()";
  call_node->GetGraph()->InstallToGlobal(key, global);

  auto g = call_node->getSubGraph();
  auto &alloc = g->allocator();
  auto retVal = alloc.NewValueNode(res, LOAD_GLOBAL, -1, {});
  retVal->setName(key);
  retVal->setGraph(call_node->GetGraph());
  g->addInstr(retVal);
  g->setRetVal(retVal);
  call_node->setInlineReason(kInline);

  AbstractNodeList b = {nullptr, nullptr};
  b.push_back(call_node->GetGraph()->allocator().NewInstrNode(POP_TOP, 0));
  call_node->setExtraOper(reinterpret_cast<InstrNode *>(b.head()));

  return true;
}

using InstaceSubclassCheckFunc = int (*)(PyObject *, PyObject *);
template <InstaceSubclassCheckFunc pyfunc>
bool InferBuiltinInstaceSubclassCheck(CallNode *call_node) {
  Graph *g = call_node->getSubGraph();
  call_node->setVobj(AObject::MakeAObject(AObject::kTypeBool));
  call_node->setSubGraph(nullptr);
  auto &arg1 = call_node->input(1)->getVobj();
  auto &arg2 = call_node->input(2)->getVobj();
  if (arg1 == nullptr || arg2 == nullptr || arg1->GetPyObject().ptr() == nullptr ||
      arg2->GetPyObject().ptr() == nullptr) {
    return false;
  }
  int stat = pyfunc(arg1->GetPyObject().ptr(), arg2->GetPyObject().ptr());
  if (stat < 0) {
    PyErr_Clear();
    return false;
  }
  AObject *res = AObject::Convert(py::bool_(stat));
  call_node->setVobj(res);
  if (g->GuardValueNode(call_node)) {
    call_node->setSubGraph(g);
    auto &alloc = g->allocator();
    auto retVal = alloc.NewValueNode(res, LOAD_CONST, -1, {});
    retVal->setGraph(call_node->GetGraph());
    g->addInstr(retVal);
    g->setRetVal(retVal);
    call_node->setInlineReason(kInline);

    AbstractNodeList b = {nullptr, nullptr};
    b.push_back(call_node->GetGraph()->allocator().NewInstrNode(POP_TOP, 0));
    b.push_back(call_node->GetGraph()->allocator().NewInstrNode(POP_TOP, 0));
    b.push_back(call_node->GetGraph()->allocator().NewInstrNode(POP_TOP, 0));
    call_node->setExtraOper(reinterpret_cast<InstrNode *>(b.head()));
    return true;
  }
  return false;
}

static py::object GetGradClass() {
  PyObject *m = PyImport_GetModule(py::str("mindspore._c_expression").ptr());
  if (m == nullptr) {
    PyErr_Clear();
    return py::object();
  }
  PyObject *type = PyDict_GetItemString(PyModule_GetDict(m), kMindsporeNameGradOperation);
  Py_XDECREF(m);
  return py::cast<py::object>(type);
}

static bool check_GradOperation_(const py::object &o) {
  py::object ptype = GetGradClass();
  PyObject *type = PyType_Check(o.ptr()) ? o.ptr() : reinterpret_cast<PyObject *>(Py_TYPE(o.ptr()));
  return ptype.ptr() == nullptr ? false : PyObject_IsSubclass(type, ptype.ptr());
}

bool infer_GradOperation_(CallNode *call_node) {
  call_node->setSubGraph(nullptr);
  const auto &vo = call_node->input(0)->getVobj();
  if (vo && vo->GetType() == AObject::kTypeType) {
    GraphBuilder::HandleCallClass(call_node);
    return false;
  }
  call_node->setVobj(AObject::MakeAObject(AObject::kTypeFunction));
  py::object func = GraphBuilder::FindPyFunc(call_node->input(1)->getVobj());
  if (func.ptr() == nullptr) {
    return false;
  }
  (void)graph_jit_should_compile(func, py::dict());
  auto jcr = getJitCompileResults(PyFunction_GET_CODE(func.ptr()));
  *jcr->conf = call_node->GetGraph()->Config();
  return false;
}

static bool support_infer_primitive(PyObject *obj) {
  if (obj == nullptr) {
    return false;
  }
  if (py::isinstance<mindspore::PrimitivePyAdapter>(obj)) {
    auto inst = mindspore::jit::graph::InferEngine::GetInstance();
    return inst->SupportInfer(obj);
  }
  return false;
}

static bool check_primitive(const py::object &func) {
  return AObject::GetPyType(func.ptr()) == AObject::kTypePrimitive;
}

bool infer_primitive(CallNode *call_node) {
  static const std::unordered_map<std::string, AObject::Type> not_ret_tensor_prim = {
    {"Prim[_get_grad_op]<constexpr_prim=True>", AObject::kTypeAnyValue},
    {"Prim[DType]", AObject::kTypeAnyValue},
  };
  call_node->setVobj(AObject::MakeAObject(AObject::kTypeTensor));
  call_node->setSubGraph(nullptr);
  PyObject *prim = call_node->input(0)->getVobj()->GetPyObject().ptr();
  std::string prim_key = std::string(py::str(prim));
  if (prim_key == "Prim[_get_grad_op]<constexpr_prim=True>") {
    AbstractType *type = static_cast<AbstractType *>(AObject::Convert(GetGradClass()));
    AObject *res =
      type != nullptr ? type->BuildAbstractInstance({}, CALL_FUNCTION) : AObject::MakeAObject(AObject::kTypeAnyValue);
    call_node->setVobj(res);
    return false;
  }

  auto iter = not_ret_tensor_prim.find(prim_key);
  if (iter != not_ret_tensor_prim.end()) {
    call_node->setVobj(AObject::MakeAObject(iter->second));
  } else {
    call_node->setVobj(AObject::MakeAObject(AObject::kTypeTensor));
  }
  if (!support_infer_primitive(prim)) {
    return false;
  }

  std::vector<PyObject *> list;
  bool infer_fail = false;
  for (size_t i = 1; !infer_fail && i < call_node->getInputs().size(); i++) {
    AObject *p = call_node->input(i)->getVobj();
    PyObject *o = p ? p->GetPyObject().ptr() : nullptr;
    list.push_back(o);
    infer_fail = o == nullptr;
  }
  if (infer_fail) {
    return false;
  }

  auto inst = mindspore::jit::graph::InferEngine::GetInstance();
  PyObject *ret = inst->InferPrimitive(prim, list);
  if (ret == nullptr) {
    return false;
  }
  call_node->setVobj(AObject::Convert(ret));
  Py_DECREF(ret);
  return false;
}

// special function list
// special function that mindspore support and not inline,
// the return values or type can be infer
static std::unordered_map<std::string, SpecialAction> not_inline_white_list = {
  // sub-class
  {kMindsporeNameGradOperation, {check_GradOperation_, infer_GradOperation_}},
  {kMindsporeNamePrimitive, {check_primitive, infer_primitive}},
  // function exact equal
  {kMindsporeNameGetCachePrim, {check__get_cache_prim, infer__get_cache_prim}},
  {kBuiltinNameLen, {check_builtin_cfunc, infer_builtin_len}},
  {kBuiltinNameAbs, {check_builtin_cfunc, DECLEAR_INFER_BUILTIN_ONE_ARG(kBuiltinNameAbs)}},
  // TODO(30316449): check hook for each item
  {kBuiltinNameAll, {check_builtin_cfunc, DECLEAR_INFER_BUILTIN_ONE_ARG(kBuiltinNameAll)}},
  // TODO(30316449): check hook for each item
  {kBuiltinNameAny, {check_builtin_cfunc, DECLEAR_INFER_BUILTIN_ONE_ARG(kBuiltinNameAny)}},
  {kBuiltinNameHash, {check_builtin_cfunc, DECLEAR_INFER_BUILTIN_ONE_ARG(kBuiltinNameHash)}},
  {kBuiltinNameIsinstance, {check_builtin_cfunc, InferBuiltinInstaceSubclassCheck<PyObject_IsInstance>}},
  {kBuiltinNameIssubclass, {check_builtin_cfunc, InferBuiltinInstaceSubclassCheck<PyObject_IsSubclass>}},
  {kBuiltinNameId, {check_builtin_cfunc, SetCallResType<AObject::kTypeInt>}},
  {kBuiltinNameOrd, {check_builtin_cfunc, DECLEAR_INFER_BUILTIN_ONE_ARG(kBuiltinNameOrd)}},
  {kBuiltinNameGlobals, {check_builtin_cfunc, InferBuiltinGlobals}},
  {kBuiltinNameCallable, {check_builtin_cfunc, DECLEAR_INFER_BUILTIN_ONE_ARG(kBuiltinNameCallable)}},
  {kBuiltinNameGetattr, {check_builtin_cfunc, infer_builtin_getattr}},
  {kBuiltinNameHasattr, {check_builtin_cfunc, SetCallResType<AObject::kTypeBool>}},
};

static const char *getFuncName(const py::object &f) {
  PyObject *func = f.ptr();
  if (PyCFunction_Check(func)) {
    return reinterpret_cast<PyCFunctionObject *>(func)->m_ml->ml_name;
  }
  PyCodeObject *co = nullptr;
  if (PyMethod_Check(func)) {
    func = PyMethod_GET_FUNCTION(func);
  }
  if (PyFunction_Check(func)) {
    co = reinterpret_cast<PyCodeObject *>(PyFunction_GET_CODE(func));
  }
  if (co) {
    return PyUnicode_AsUTF8(co->co_name);
  }
  PyTypeObject *tp = PyType_Check(func) ? reinterpret_cast<PyTypeObject *>(func) : Py_TYPE(func);
  const char *res = strrchr(tp->tp_name, '.');
  return res ? res + 1 : tp->tp_name;
}

bool isNoNeedInineAndMinsporeSupportFunc(const py::object &f, std::string *speical_func_key, bool bInferPrimitive) {
  if (f.ptr() == nullptr) {
    return false;
  }
  *speical_func_key = getFuncName(f);
  auto iter = not_inline_white_list.find(*speical_func_key);
  if (iter != not_inline_white_list.end()) {
    return iter->second.check(f);
  }
  if (bInferPrimitive && check_primitive(f)) {
    *speical_func_key = kMindsporeNamePrimitive;
    return true;
  }
  if (check_GradOperation_(f)) {
    *speical_func_key = kMindsporeNameGradOperation;
    return true;
  }
  return false;
}

bool handleSpecialFunc(const std::string &key, CallNode *n) {
  MS_LOG(DEBUG) << "specialize for " << key;
  return not_inline_white_list.find(key)->second.infer(n);
}
}  // namespace graph
}  // namespace jit
}  // namespace mindspore

#include "guard.h"
#include "pipeline/jit/graph_jit/utils/utils.h"
#include "pybind11/pybind11.h"
#include "pybind_api/ir/primitive_py.h"
#include "pybind_api/ir/cell_py.h"
#include "include/common/utils/convert_utils_py.h"

namespace mindspore {
namespace jit {
namespace graph {

std::string CFG_SPECIALIZE_INT_FLOAT = "specialize_int_float";
std::string CFG_SPECIALIZE_TENSOR = "specialize_tensor";

static std::map<std::string, bool> g_mapDefaultConfig = {
  {CFG_SPECIALIZE_INT_FLOAT, true},
  {CFG_SPECIALIZE_TENSOR, false},
};

class ReprRecursionScope {
 public:
  ReprRecursionScope(PyObject *v) : v_(v), stat_(Py_ReprEnter(v_)) {}
  ~ReprRecursionScope() { Py_ReprLeave(v_); }
  PyObject *v_;
  int stat_;
};

static bool CheckLiteral(PyObject *obj) {
  ReprRecursionScope scope(obj);
  if (scope.stat_ != 0) {
    return scope.stat_ > 0;
  }
  if(PyLong_Check(obj) || PyFloat_Check(obj) || PyBool_Check(obj) || PyUnicode_Check(obj) || PyBytes_Check(obj) || PyComplex_Check(obj)) {
    return true;
  } else if (PyList_Check(obj)) {
    for (Py_ssize_t i = 0; i < PyList_Size(obj); ++i) {
      PyObject *item = PyList_GetItem(obj, i);
      if (!CheckLiteral(item)) {
        return false;
      }
    }
    return true;
  } else if (PyTuple_Check(obj)) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(obj); ++i) {
      PyObject *item = PyTuple_GET_ITEM(obj, i);
      if (!CheckLiteral(item)) {
        return false;
      }
    }
    return true;
  } else if (PySet_Check(obj) || PyFrozenSet_Check(obj)) {
    Py_ssize_t pos = 0;
    PyObject *item;
    Py_hash_t hash;
    while (_PySet_NextEntry(obj, &pos, &item, &hash)) {
      if (!CheckLiteral(item)) {
        return false;
      }
    }
    return true;
  } else if (PyDict_Check(obj)) {
    Py_ssize_t pos = 0;
    PyObject *key, *val;
    while (PyDict_Next(obj, &pos, &key, &val)) {
      if (!CheckLiteral(key) || !CheckLiteral(val)) {
        return false;
      }
    }
    return true;
  } else {
    return false;
  }
}

bool CheckOwnerIsCell(TracePtr var) {
  if (py::isinstance<mindspore::Cell>(var->GetObject())) {
    return true;
  } else if (var->GetOrigin() != NULL) {
    return CheckOwnerIsCell(var);
  } else {
    return false;
  }
}

OptGuard::OptGuard() {
  config_ = g_mapDefaultConfig;
}

OptGuard::OptGuard(std::map<std::string, bool> &cfg) {
  UpdateConfig(cfg);
}

bool OptGuard::Check(PyFrameObject *frame, bool print) {
  for (size_t i = 0; i < guardList_.size(); ++i) {
    GuardItemPtr item = guardList_[i];
    if (!item->Check(frame)) {
      // reorder list to speed up check on next run
      GuardItemPtr tmp = item;
      guardList_.erase(guardList_.begin() + i);
      guardList_.insert(guardList_.begin(), tmp);
      if (print) {
        GRAGH_JIT_LOG_F("Guard check fail: %s\n", item->ToString().c_str());
      } else {
        MS_LOG(DEBUG) << "Guard check fail:" << item->ToString();
      }
      return false;
    }
  }
  return true;
}

bool OptGuard::GuardOn(TracePtr var, GuardLevel tp, bool needSpecialize, int recurseDepth) {
  // Now we have TypeGuard IdGuard NameGuard AttrGuard EqGuard, let's add guard to guardlist based on type
  PyObject *obj = var->GetObject();
  GuardItemPtr item = nullptr;
  if (obj != NULL) {
    py::object py_obj = py::reinterpret_borrow<py::object>(obj);
    if (IsStubTensor(py_obj)) {
      py_obj = python_adapter::CallPyObjMethod(py_obj, "stub_sync");
      obj = py_obj.ptr();
    }
    if (tp == GuardLevel::GDeduce) {
      if (CheckLiteral(obj)) {
        if ((PyLong_Check(obj) || PyFloat_Check(obj)) &&
            (config_.find(CFG_SPECIALIZE_INT_FLOAT) != config_.end() && config_[CFG_SPECIALIZE_INT_FLOAT])) {
          // need take dynamic symbolic into account
          if ((var->GetOriginType() == TraceType::Global || var->GetOriginType() == TraceType::BuiltIn) ||
              var->GetOriginType() == TraceType::Param || var->GetTraceType() == TraceType::Item ||
              var->GetTraceType() == TraceType::Attr) {
            item = GuardEqual(var, true, INT_MAX);
          } else {
            item = GuardType(var);
          }
        } else {
          item = GuardEqual(var, false, 0);
        }
      } else if (PyFrozenSet_Check(obj)) {
        item = GuardId(var);
      } else if (PyFunction_Check(obj) || PyMethod_Check(obj) || PyInstanceMethod_Check(obj)) {
        item = GuardEqual(var, false, 0);
      } else if (PyType_Check(obj)) {
        item = GuardEqual(var, false, 0);
      } else if (PyList_Check(obj) || PyTuple_Check(obj) || PySet_Check(obj) || PyDict_Check(obj)) {
        // due to the failure of CheckLiteral, it need check size and element type
        item = GuardEqual(var, false, 0);
      } else if (PySlice_Check(obj)) {
        item = GuardType(var);
      } else if (py::isinstance<py::array>(obj)) {
        item = GuardId(var);
      } else if (py::isinstance<mindspore::Type>(obj)) {
        item = GuardEqual(var, true, INT_MAX);
      } else if (py::isinstance<mindspore::tensor::MapTensor>(obj) || py::isinstance<mindspore::tensor::Tensor>(obj)
        || py::isinstance<mindspore::tensor::MetaTensor>(obj) || py::isinstance<mindspore::tensor::CSRTensor>(obj)
        || py::isinstance<mindspore::tensor::RowTensor>(obj) || py::isinstance<mindspore::tensor::COOTensor>(obj)
        || py::isinstance<mindspore::tensor::TensorData>(obj)) {
        // Tensor data will be checked for (!is_parameter || param->requires_grad()) to decide whether it need specialize
        if (CheckOwnerIsCell(var)) {
          if (var->GetOriginType() == TraceType::Const) {
            item = GuardId(var);
          } else {
            item = GuardEqual(var, true, INT_MAX);
          }
        } else if (var->GetOriginType() == TraceType::Const) {
          item = GuardId(var);
        } else if (config_.find(CFG_SPECIALIZE_TENSOR) == config_.end() || !config_[CFG_SPECIALIZE_TENSOR]) {
          item = GuardEqual(var, false, INT_MAX);
        } else {
          item = GuardEqual(var, true, INT_MAX);
        }
      } else if (py::isinstance<mindspore::PrimitivePyAdapter>(obj)) {
        if (CheckOwnerIsCell(var)) {
          item = GuardEqual(var, true, INT_MAX);
        } else {
          item = GuardType(var);
        }
      } else if (py::isinstance<mindspore::Cell>(obj)) {
        item = GuardId(var);
      } else if (py::isinstance<mindspore::ParamInfo>(obj)) {
        item = GuardEqual(var, true, INT_MAX);
      } else {
        item = GuardType(var);
      }
    } else if (tp == GuardLevel::GId) {
      item = GuardId(var);
    } else if (tp == GuardLevel::GType) {
      item = GuardType(var);
    } else if (tp == GuardLevel::GAttr) {
      item = GuardAttr(var);
    } else if (tp == GuardLevel::GEqual) {
      item = GuardEqual(var, needSpecialize, recurseDepth);
    }
  } else {
    // Check obj == None
    item = GuardEqual(var, 0);
  }
  if (item != nullptr) {
    guardList_.push_back(item);
    return true;
  } else {
    return false;
  }
}

std::string OptGuard::GetDescript() {
  std::string ret;
  for (auto item : guardList_) {
    ret += ";" + item->ToString();
  }
  if (ret.size() > 0) {
    ret = ret.substr(1);
  }
  return ret;
}

void OptGuard::UpdateConfig(std::map<std::string, bool> &config) {
  for (auto item : config) {
    if (g_mapDefaultConfig.find(item.first) != g_mapDefaultConfig.end()) {
      config_[item.first] = item.second;
    }
  }
}

#ifndef ASSERT_TRUE
#define ASSERT_TRUE(x) \
  if (x) \
    printf("Success to check %s in %s:%d\n", #x, __FUNCTION__, __LINE__); \
  else \
    printf("Fail to check %s in %s:%d\n", #x, __FUNCTION__, __LINE__);
#endif

#ifndef ASSERT_FALSE
#define ASSERT_FALSE(x) \
  if (!x) \
    printf("Success to check %s in %s:%d\n", #x, __FUNCTION__, __LINE__); \
  else \
    printf("Fail to check %s in %s:%d\n", #x, __FUNCTION__, __LINE__);
#endif

static void CheckGuardId() {
  py::function fnA = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectA");
  py::function fnB = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectB");
  py::function fnC = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectC");
  py::object objA = fnA();
  py::object objB = fnB();
  py::object objC = fnC();
  PyObject *pA, *pB, *pC;
  pA = objA.ptr();
  pB = objB.ptr();
  pC = objC.ptr();
  ConstTracePtr tA = std::make_shared<ConstTrace>(pA, 0);
  ConstTracePtr tB = std::make_shared<ConstTrace>(pB, 1);
  ConstTracePtr tC = std::make_shared<ConstTrace>(pC, 2);
  GuardItemPtr gA = GuardId(tA);
  GuardItemPtr gB = GuardId(tB);
  GuardItemPtr gC = GuardId(tC);
  ASSERT_TRUE(gA->Check(pA));
  ASSERT_TRUE(gB->Check(pB));
  ASSERT_TRUE(gC->Check(pC));
  ASSERT_FALSE(gA->Check(pB));
  ASSERT_FALSE(gB->Check(pC));
  ASSERT_FALSE(gC->Check(pA));
}

static void CheckGuardType() {
  py::function fnA = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectA");
  py::function fnB = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectB");
  py::function fnC = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectC");
  py::object objA = fnA();
  py::object objB = fnB();
  py::object objC = fnC();
  PyObject *pA, *pB, *pC;
  pA = objA.ptr();
  pB = objB.ptr();
  pC = objC.ptr();
  ConstTracePtr tA = std::make_shared<ConstTrace>(pA, 0);
  ConstTracePtr tB = std::make_shared<ConstTrace>(pB, 1);
  ConstTracePtr tC = std::make_shared<ConstTrace>(pC, 2);
  GuardItemPtr gA = GuardType(tA);
  GuardItemPtr gB = GuardType(tB);
  GuardItemPtr gC = GuardType(tC);
  ASSERT_TRUE(gA->Check(pA));
  ASSERT_TRUE(gB->Check(pB));
  ASSERT_TRUE(gC->Check(pC));
  ASSERT_FALSE(gA->Check(pB));
  ASSERT_FALSE(gB->Check(pC));
  ASSERT_FALSE(gC->Check(pA));
}

static void CheckGuardAttr() {
  std::string attrToCheck = "test_val";
  py::str strAttr("test_val", strlen("test_val"));
  py::function fnA = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectA");
  py::object objA = fnA();
  PyObject *pA = objA.ptr();
  ConstTracePtr tA = std::make_shared<ConstTrace>(pA, 0);
  AttrTracePtr attrA = std::make_shared<AttrTrace>(nullptr, tA, attrToCheck);
  GuardItemPtr gA = GuardAttr(attrA);
  ASSERT_TRUE(gA->Check(pA));
  py::int_ val(1);
  PyObject_SetAttrString(objA.ptr(), attrToCheck.c_str(), val.ptr());
  ASSERT_FALSE(gA->Check(pA));
  PyObject_DelAttrString(objA.ptr(), attrToCheck.c_str());
  ASSERT_TRUE(gA->Check(pA));
}

static void CheckGuardEqualInt() {
  // test int
  py::int_ intVal1(10), intVal2(20);
  GuardItemPtr gInt1 = GuardEqual(std::make_shared<ConstTrace>(intVal1.ptr(), 0), false, 0);
  GuardItemPtr gInt2 = GuardEqual(std::make_shared<ConstTrace>(intVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gInt1->Check(intVal1.ptr()));
  ASSERT_TRUE(gInt1->Check(intVal2.ptr()));
  ASSERT_TRUE(gInt2->Check(intVal1.ptr()));
  ASSERT_FALSE(gInt2->Check(intVal2.ptr()));
}

static void CheckGuardEqualFloat() {
  // test float
  py::float_ floatVal1(1.0), floatVal2(2.0);
  GuardItemPtr gFloat1 = GuardEqual(std::make_shared<ConstTrace>(floatVal1.ptr(), 0), false, 0);
  GuardItemPtr gFloat2 = GuardEqual(std::make_shared<ConstTrace>(floatVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gFloat1->Check(floatVal1.ptr()));
  ASSERT_TRUE(gFloat1->Check(floatVal2.ptr()));
  ASSERT_TRUE(gFloat2->Check(floatVal1.ptr()));
  ASSERT_FALSE(gFloat2->Check(floatVal2.ptr()));
}

static void CheckGuardEqualBool() {
  // test bool
  py::bool_ boolVal1(true), boolVal2(false);
  GuardItemPtr gBool1 = GuardEqual(std::make_shared<ConstTrace>(boolVal1.ptr(), 0), false, 0);
  GuardItemPtr gBool2 = GuardEqual(std::make_shared<ConstTrace>(boolVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gBool1->Check(boolVal1.ptr()));
  ASSERT_TRUE(gBool1->Check(boolVal2.ptr()));
  ASSERT_TRUE(gBool2->Check(boolVal1.ptr()));
  ASSERT_FALSE(gBool2->Check(boolVal2.ptr()));
}

static void CheckGuardEqualBytes() {
  // test bytes
  py::bytes bytesVal1("mindspore.cn"), bytesVal2("mindspore.com");
  GuardItemPtr gBytes1 = GuardEqual(std::make_shared<ConstTrace>(bytesVal1.ptr(), 0), false, 0);
  GuardItemPtr gBytes2 = GuardEqual(std::make_shared<ConstTrace>(bytesVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gBytes1->Check(bytesVal1.ptr()));
  // length is different although type is the same
  ASSERT_FALSE(gBytes1->Check(bytesVal2.ptr()));
  ASSERT_TRUE(gBytes2->Check(bytesVal1.ptr()));
  ASSERT_FALSE(gBytes2->Check(bytesVal2.ptr()));
}

static void CheckGuardEqualString() {
  // test string
  py::str strVal1("mindspore.cn", strlen("mindspore.cn")), strVal2("mindspore.com", strlen("mindspore.com"));
  GuardItemPtr gStr1 = GuardEqual(std::make_shared<ConstTrace>(strVal1.ptr(), 0), false, 0);
  GuardItemPtr gStr2 = GuardEqual(std::make_shared<ConstTrace>(strVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gStr1->Check(strVal1.ptr()));
  // type is the same
  ASSERT_TRUE(gStr1->Check(strVal2.ptr()));
  ASSERT_TRUE(gStr2->Check(strVal1.ptr()));
  ASSERT_FALSE(gStr2->Check(strVal2.ptr()));
}

static void CheckGuardEqualList() {
  // test list
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit", "create_object");
  py::list listVal1 = fnCreate(py::int_(1), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.com", strlen("mindspore.com")));
  py::list listVal2 = fnCreate(py::int_(1), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.en", strlen("mindspore.en")));
  py::list listVal3 = fnCreate(py::int_(1), py::float_(2.1), py::str("mindspore.com", strlen("mindspore.com")), py::bytes("mindspore.cn"));
  GuardItemPtr gList1 = GuardEqual(std::make_shared<ConstTrace>(listVal1.ptr(), 0), false, 0);
  GuardItemPtr gList2 = GuardEqual(std::make_shared<ConstTrace>(listVal1.ptr(), 0), true, 0);
  GuardItemPtr gList3 = GuardEqual(std::make_shared<ConstTrace>(listVal1.ptr(), 0), false, INT_MAX);
  GuardItemPtr gList4 = GuardEqual(std::make_shared<ConstTrace>(listVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gList1->Check(listVal1.ptr()));
  ASSERT_TRUE(gList1->Check(listVal2.ptr()));
  // type of elements in list is different
  ASSERT_FALSE(gList1->Check(listVal3.ptr()));
  ASSERT_TRUE(gList2->Check(listVal1.ptr()));
  ASSERT_FALSE(gList2->Check(listVal2.ptr()));
  ASSERT_FALSE(gList2->Check(listVal3.ptr()));
  ASSERT_TRUE(gList3->Check(listVal1.ptr()));
  // type is the same
  ASSERT_TRUE(gList3->Check(listVal2.ptr()));
  // type of elements in list is different
  ASSERT_FALSE(gList3->Check(listVal3.ptr()));
  ASSERT_TRUE(gList4->Check(listVal1.ptr()));
  ASSERT_FALSE(gList4->Check(listVal2.ptr()));
  ASSERT_FALSE(gList4->Check(listVal3.ptr()));
}

static void CheckGuardEqualTuple() {
  // test tuple
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::tuple tupleVal1 = fnCreate(py::int_(2), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.com", strlen("mindspore.com")));
  py::tuple tupleVal2 = fnCreate(py::int_(2), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.en", strlen("mindspore.en")));
  py::tuple tupleVal3 = fnCreate(py::int_(2), py::float_(2.1), py::str("mindspore.com", strlen("mindspore.com")), py::bytes("mindspore.cn"));
  GuardItemPtr gTuple1 = GuardEqual(std::make_shared<ConstTrace>(tupleVal1.ptr(), 0), false, 0);
  GuardItemPtr gTuple2 = GuardEqual(std::make_shared<ConstTrace>(tupleVal1.ptr(), 0), true, 0);
  GuardItemPtr gTuple3 = GuardEqual(std::make_shared<ConstTrace>(tupleVal1.ptr(), 0), false, INT_MAX);
  GuardItemPtr gTuple4 = GuardEqual(std::make_shared<ConstTrace>(tupleVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gTuple1->Check(tupleVal1.ptr()));
  ASSERT_TRUE(gTuple1->Check(tupleVal2.ptr()));
  // type of elements in list is different
  ASSERT_FALSE(gTuple1->Check(tupleVal3.ptr()));
  ASSERT_TRUE(gTuple2->Check(tupleVal1.ptr()));
  ASSERT_FALSE(gTuple2->Check(tupleVal2.ptr()));
  ASSERT_FALSE(gTuple2->Check(tupleVal3.ptr()));
  ASSERT_TRUE(gTuple3->Check(tupleVal1.ptr()));
  // type is the same
  ASSERT_TRUE(gTuple3->Check(tupleVal2.ptr()));
  // type of elements in list is different
  ASSERT_FALSE(gTuple3->Check(tupleVal3.ptr()));
  ASSERT_TRUE(gTuple4->Check(tupleVal1.ptr()));
  ASSERT_FALSE(gTuple4->Check(tupleVal2.ptr()));
  ASSERT_FALSE(gTuple4->Check(tupleVal3.ptr()));
}

static void CheckGuardEqualSet() {
  // test set
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::set setVal1 = fnCreate(py::int_(3), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.com", strlen("mindspore.com")));
  py::set setVal2 = fnCreate(py::int_(3), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.en", strlen("mindspore.en")));
  py::set setVal3 = fnCreate(py::int_(3), py::float_(2.1), py::str("mindspore.com", strlen("mindspore.com")), py::bytes("mindspore.cn"));
  GuardItemPtr gSet1 = GuardEqual(std::make_shared<ConstTrace>(setVal1.ptr(), 0), false, 0);
  GuardItemPtr gSet2 = GuardEqual(std::make_shared<ConstTrace>(setVal1.ptr(), 0), true, 0);
  GuardItemPtr gSet3 = GuardEqual(std::make_shared<ConstTrace>(setVal1.ptr(), 0), false, INT_MAX);
  GuardItemPtr gSet4 = GuardEqual(std::make_shared<ConstTrace>(setVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gSet1->Check(setVal1.ptr()));
  ASSERT_TRUE(gSet1->Check(setVal2.ptr()));
  // type of elements in list is same although different order
  ASSERT_TRUE(gSet1->Check(setVal3.ptr()));
  ASSERT_TRUE(gSet2->Check(setVal1.ptr()));
  ASSERT_FALSE(gSet2->Check(setVal2.ptr()));
  // for set, don't care order
  ASSERT_TRUE(gSet2->Check(setVal3.ptr()));
  ASSERT_TRUE(gSet3->Check(setVal1.ptr()));
  // type is the same
  ASSERT_TRUE(gSet3->Check(setVal2.ptr()));
  // type of elements in list is different
  ASSERT_TRUE(gSet3->Check(setVal3.ptr()));
  ASSERT_TRUE(gSet4->Check(setVal1.ptr()));
  ASSERT_FALSE(gSet4->Check(setVal2.ptr()));
  ASSERT_TRUE(gSet4->Check(setVal3.ptr()));
}

static void CheckGuardEqualFrozenSet() {
  // test frozenset
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object frozensetVal1 = fnCreate(py::int_(4), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.com", strlen("mindspore.com")));
  py::object frozensetVal2 = fnCreate(py::int_(4), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.en", strlen("mindspore.en")));
  py::object frozensetVal3 = fnCreate(py::int_(4), py::float_(2.1), py::str("mindspore.com", strlen("mindspore.com")), py::bytes("mindspore.cn"));
  GuardItemPtr gFrozenset1 = GuardEqual(std::make_shared<ConstTrace>(frozensetVal1.ptr(), 0), false, 0);
  GuardItemPtr gFrozenset2 = GuardEqual(std::make_shared<ConstTrace>(frozensetVal1.ptr(), 0), true, 0);
  GuardItemPtr gFrozenset3 = GuardEqual(std::make_shared<ConstTrace>(frozensetVal1.ptr(), 0), false, INT_MAX);
  GuardItemPtr gFrozenset4 = GuardEqual(std::make_shared<ConstTrace>(frozensetVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gFrozenset1->Check(frozensetVal1.ptr()));
  ASSERT_TRUE(gFrozenset1->Check(frozensetVal2.ptr()));
  // type of elements in list is different
  ASSERT_TRUE(gFrozenset1->Check(frozensetVal3.ptr()));
  ASSERT_TRUE(gFrozenset2->Check(frozensetVal1.ptr()));
  ASSERT_FALSE(gFrozenset2->Check(frozensetVal2.ptr()));
  ASSERT_TRUE(gFrozenset2->Check(frozensetVal3.ptr()));
  ASSERT_TRUE(gFrozenset3->Check(frozensetVal1.ptr()));
  // type is the same
  ASSERT_TRUE(gFrozenset3->Check(frozensetVal2.ptr()));
  // type of elements in list is different
  ASSERT_TRUE(gFrozenset3->Check(frozensetVal3.ptr()));
  ASSERT_TRUE(gFrozenset4->Check(frozensetVal1.ptr()));
  ASSERT_FALSE(gFrozenset4->Check(frozensetVal2.ptr()));
  ASSERT_TRUE(gFrozenset4->Check(frozensetVal3.ptr()));
}

static void CheckGuardEqualDict() {
  // test dict
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::dict dictVal1 = fnCreate(py::int_(5),
    fnCreate(py::int_(1), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.com", strlen("mindspore.com"))),
    fnCreate(py::int_(1), py::str("mindspore.com", strlen("mindspore.com")), py::bytes("mindspore.cn"), py::float_(2.1)));
  py::dict dictVal2 = fnCreate(py::int_(5),
    fnCreate(py::int_(1), py::float_(2.1), py::bytes("mindspore.cn"), py::str("mindspore.en", strlen("mindspore.en"))),
    fnCreate(py::int_(1), py::bytes("mindspore.cn"), py::str("mindspore.en", strlen("mindspore.en")), py::float_(2.1)));
  py::dict dictVal3 = fnCreate(py::int_(5),
    fnCreate(py::int_(1), py::float_(2.1), py::str("mindspore.com", strlen("mindspore.com")), py::bytes("mindspore.cn")),
    fnCreate(py::int_(1), py::bytes("mindspore.cn"), py::str("mindspore.com", strlen("mindspore.com")), py::float_(2.1)));
  GuardItemPtr gDict1 = GuardEqual(std::make_shared<ConstTrace>(dictVal1.ptr(), 0), false, 0);
  GuardItemPtr gDict2 = GuardEqual(std::make_shared<ConstTrace>(dictVal1.ptr(), 0), true, 0);
  GuardItemPtr gDict3 = GuardEqual(std::make_shared<ConstTrace>(dictVal1.ptr(), 0), false, INT_MAX);
  GuardItemPtr gDict4 = GuardEqual(std::make_shared<ConstTrace>(dictVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gDict1->Check(dictVal1.ptr()));
  ASSERT_FALSE(gDict1->Check(dictVal2.ptr()));
  // type of elements in list is different
  ASSERT_FALSE(gDict1->Check(dictVal3.ptr()));
  ASSERT_TRUE(gDict2->Check(dictVal1.ptr()));
  ASSERT_FALSE(gDict2->Check(dictVal2.ptr()));
  ASSERT_FALSE(gDict2->Check(dictVal3.ptr()));
  ASSERT_TRUE(gDict3->Check(dictVal1.ptr()));
  // length is different although type is the same
  ASSERT_FALSE(gDict3->Check(dictVal2.ptr()));
  // type of elements in list is different
  ASSERT_FALSE(gDict3->Check(dictVal3.ptr()));
  ASSERT_TRUE(gDict4->Check(dictVal1.ptr()));
  ASSERT_FALSE(gDict4->Check(dictVal2.ptr()));
  ASSERT_FALSE(gDict4->Check(dictVal3.ptr()));
}

static void CheckGuardEqualComplex() {
  // test complex
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object complexVal1 = fnCreate(py::int_(6), py::float_(1.0), py::float_(2.1));
  py::object complexVal2 = fnCreate(py::int_(6), py::float_(2.1), py::float_(1.0));
  GuardItemPtr gComplex1 = GuardEqual(std::make_shared<ConstTrace>(complexVal1.ptr(), 0), false, 0);
  GuardItemPtr gComplex2 = GuardEqual(std::make_shared<ConstTrace>(complexVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gComplex1->Check(complexVal1.ptr()));
  ASSERT_TRUE(gComplex1->Check(complexVal2.ptr()));
  ASSERT_TRUE(gComplex2->Check(complexVal1.ptr()));
  ASSERT_FALSE(gComplex2->Check(complexVal2.ptr()));
}

static void CheckGuardEqualSlice() {
  // test slice
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::slice sliceVal1 = fnCreate(py::int_(7), py::int_(1), py::int_(2), py::int_(3));
  py::slice sliceVal2 = fnCreate(py::int_(7), py::int_(3), py::int_(2), py::int_(1));
  GuardItemPtr gSlice1 = GuardEqual(std::make_shared<ConstTrace>(sliceVal1.ptr(), 0), false, 0);
  GuardItemPtr gSlice2 = GuardEqual(std::make_shared<ConstTrace>(sliceVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gSlice1->Check(sliceVal1.ptr()));
  ASSERT_TRUE(gSlice1->Check(sliceVal2.ptr()));
  ASSERT_TRUE(gSlice2->Check(sliceVal1.ptr()));
  ASSERT_FALSE(gSlice2->Check(sliceVal2.ptr()));
}

static void CheckGuardEqualFunction() {
  // test function
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::function funcVal1 = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "get_objectA");
  GuardItemPtr gFunc1 = GuardEqual(std::make_shared<ConstTrace>(funcVal1.ptr(), 0), false, 0);
  GuardItemPtr gFunc2 = GuardEqual(std::make_shared<ConstTrace>(funcVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gFunc1->Check(funcVal1.ptr()));
  //code different
  ASSERT_FALSE(gFunc1->Check(fnCreate.ptr()));
  ASSERT_TRUE(gFunc2->Check(funcVal1.ptr()));
  ASSERT_FALSE(gFunc2->Check(fnCreate.ptr()));
}

static void CheckGuardEqualMethod() {
  // test method
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::function methodVal1 = fnCreate(py::int_(8), py::int_(0));
  py::function methodVal2 = fnCreate(py::int_(8), py::int_(1));
  GuardItemPtr gMethod1 = GuardEqual(std::make_shared<ConstTrace>(methodVal1.ptr(), 0), false, 0);
  GuardItemPtr gMethod2 = GuardEqual(std::make_shared<ConstTrace>(methodVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gMethod1->Check(methodVal1.ptr()));
  // code is different
  ASSERT_FALSE(gMethod1->Check(methodVal2.ptr()));
  ASSERT_TRUE(gMethod2->Check(methodVal1.ptr()));
  ASSERT_FALSE(gMethod2->Check(methodVal2.ptr()));
}

static void CheckGuardEqualNumpy() {
  // test numpy
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::array arrayVal1 = fnCreate(py::int_(9), py::int_(5), py::int_(3), py::int_(224), py::int_(5));
  py::array arrayVal2 = fnCreate(py::int_(9), py::int_(5), py::int_(3), py::int_(224), py::int_(5));
  GuardItemPtr gArray1 = GuardEqual(std::make_shared<ConstTrace>(arrayVal1.ptr(), 0), false, 0);
  GuardItemPtr gArray2 = GuardEqual(std::make_shared<ConstTrace>(arrayVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gArray1->Check(arrayVal1.ptr()));
  ASSERT_TRUE(gArray1->Check(arrayVal2.ptr()));
  ASSERT_TRUE(gArray2->Check(arrayVal1.ptr()));
  ASSERT_FALSE(gArray2->Check(arrayVal2.ptr()));
}

static void CheckGuardEqualDType() {
  // test mindspore dtype
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object typeVal1 = fnCreate(py::int_(10), py::int_(0));
  py::object typeVal2 = fnCreate(py::int_(10), py::int_(1));
  GuardItemPtr gType1 = GuardEqual(std::make_shared<ConstTrace>(typeVal1.ptr(), 0), false, 0);
  GuardItemPtr gType2 = GuardEqual(std::make_shared<ConstTrace>(typeVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gType1->Check(typeVal1.ptr()));
  ASSERT_TRUE(gType1->Check(typeVal2.ptr()));
  ASSERT_TRUE(gType2->Check(typeVal1.ptr()));
  ASSERT_FALSE(gType2->Check(typeVal2.ptr()));
}

static void CheckGuardEqualMapTensor() {
  // test map tensor
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object maptensorVal1 = fnCreate(py::int_(11),
    fnCreate(py::int_(1), py::int_(1), py::int_(2), py::int_(3)), py::int_(0),
    fnCreate(py::int_(1), py::int_(1), py::int_(2), py::int_(3)), py::int_(0));
  py::object maptensorVal2 = fnCreate(py::int_(11),
    fnCreate(py::int_(1), py::int_(1), py::int_(2), py::int_(3)), py::int_(0),
    fnCreate(py::int_(1), py::int_(1), py::int_(2), py::int_(3)), py::int_(0));
  GuardItemPtr gMapTensor1 = GuardEqual(std::make_shared<ConstTrace>(maptensorVal1.ptr(), 0), false, 0);
  GuardItemPtr gMapTensor2 = GuardEqual(std::make_shared<ConstTrace>(maptensorVal1.ptr(), 0), true, 0);
  GuardItemPtr gMapTensor3 = GuardEqual(std::make_shared<ConstTrace>(maptensorVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gMapTensor1->Check(maptensorVal1.ptr()));
  ASSERT_TRUE(gMapTensor1->Check(maptensorVal2.ptr()));
  ASSERT_TRUE(gMapTensor2->Check(maptensorVal1.ptr()));
  ASSERT_TRUE(gMapTensor2->Check(maptensorVal2.ptr()));
  ASSERT_TRUE(gMapTensor3->Check(maptensorVal1.ptr()));
  ASSERT_FALSE(gMapTensor3->Check(maptensorVal2.ptr()));
}

static void CheckGuardEqualTensor() {
  // test tensor
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object tensorVal1 = fnCreate(py::int_(12), fnCreate(py::int_(1), py::int_(1), py::int_(2), py::int_(3)), py::int_(0));
  py::object tensorVal2 = fnCreate(py::int_(12), fnCreate(py::int_(1), py::int_(1), py::int_(2), py::int_(3)), py::int_(0));
  GuardItemPtr gTensor1 = GuardEqual(std::make_shared<ConstTrace>(tensorVal1.ptr(), 0), false, 0);
  GuardItemPtr gTensor2 = GuardEqual(std::make_shared<ConstTrace>(tensorVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gTensor1->Check(tensorVal1.ptr()));
  ASSERT_TRUE(gTensor1->Check(tensorVal2.ptr()));
  ASSERT_TRUE(gTensor2->Check(tensorVal1.ptr()));
  ASSERT_FALSE(gTensor2->Check(tensorVal2.ptr()));
}

static void CheckGuardEqualParamInfo() {
  // test paraminfo
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object paraminfoVal1 = fnCreate(py::int_(13), py::int_(0));
  py::object paraminfoVal2 = fnCreate(py::int_(13), py::int_(1));
  GuardItemPtr gParamInfo1 = GuardEqual(std::make_shared<ConstTrace>(paraminfoVal1.ptr(), 0), false, 0);
  GuardItemPtr gParamInfo2 = GuardEqual(std::make_shared<ConstTrace>(paraminfoVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gParamInfo1->Check(paraminfoVal1.ptr()));
  ASSERT_TRUE(gParamInfo1->Check(paraminfoVal2.ptr()));
  ASSERT_TRUE(gParamInfo2->Check(paraminfoVal1.ptr()));
  ASSERT_FALSE(gParamInfo2->Check(paraminfoVal2.ptr()));
}

static void CheckGuardEqualMetaTensor() {
  // test metatensor
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object metatensorVal1 = fnCreate(py::int_(14), py::int_(0), fnCreate(py::int_(2), py::int_(1), py::int_(2), py::int_(3)), py::int_(0));
  py::object metatensorVal2 = fnCreate(py::int_(14), py::int_(0), fnCreate(py::int_(2), py::int_(1), py::int_(2), py::int_(3)), py::int_(1));
  GuardItemPtr gMetaTensor1 = GuardEqual(std::make_shared<ConstTrace>(metatensorVal1.ptr(), 0), false, 0);
  GuardItemPtr gMetaTensor2 = GuardEqual(std::make_shared<ConstTrace>(metatensorVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gMetaTensor1->Check(metatensorVal1.ptr()));
  ASSERT_FALSE(gMetaTensor1->Check(metatensorVal2.ptr()));
  ASSERT_TRUE(gMetaTensor2->Check(metatensorVal1.ptr()));
  ASSERT_FALSE(gMetaTensor2->Check(metatensorVal2.ptr()));
}

static void CheckGuardEqualROWTensor() {
  // test rowtensor
  // indices = Tensor([0])
  // values = Tensor([[1, 2]], dtype=mindspore.float32)
  // shape = (3, 2)
  //return RowTensor(indices, values, shape)
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object rowtensorVal1 = fnCreate(py::int_(15),
    fnCreate(py::int_(1), py::int_(0)),
    fnCreate(py::int_(1), fnCreate(py::int_(1), py::int_(1), py::int_(2))),
    py::int_(1),
    fnCreate(py::int_(2), py::int_(3), py::int_(2)));
  py::object rowtensorVal2 = fnCreate(py::int_(15),
    fnCreate(py::int_(1), py::int_(0)),
    fnCreate(py::int_(1), fnCreate(py::int_(1), py::int_(1), py::int_(1))),
    py::int_(1),
    fnCreate(py::int_(2), py::int_(3), py::int_(2)));
  GuardItemPtr gRowTensor1 = GuardEqual(std::make_shared<ConstTrace>(rowtensorVal1.ptr(), 0), true, 0);
  GuardItemPtr gRowTensor2 = GuardEqual(std::make_shared<ConstTrace>(rowtensorVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gRowTensor1->Check(rowtensorVal1.ptr()));
  ASSERT_TRUE(gRowTensor1->Check(rowtensorVal2.ptr()));
  ASSERT_TRUE(gRowTensor2->Check(rowtensorVal1.ptr()));
  ASSERT_FALSE(gRowTensor2->Check(rowtensorVal2.ptr()));
}

static void CheckGuardEqualCOOTensor() {
  // test cootensor
  // indices = Tensor([[0, 1], [1, 2]])
  // values = Tensor([1, 2], dtype=mindspore.float32)
  // shape = (3, 4)
  // return SparseTensor(indices, values, shape)
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object cootensorVal1 = fnCreate(py::int_(16),
    fnCreate(py::int_(1), fnCreate(py::int_(1), py::int_(0), py::int_(1)), fnCreate(py::int_(1), py::int_(1), py::int_(2))),
    fnCreate(py::int_(1), py::int_(1), py::int_(2)), py::int_(1),
    fnCreate(py::int_(2), py::int_(3), py::int_(4)));
  py::object cootensorVal2 = fnCreate(py::int_(16),
    fnCreate(py::int_(1), fnCreate(py::int_(1), py::int_(0), py::int_(1)), fnCreate(py::int_(1), py::int_(1), py::int_(2))),
    fnCreate(py::int_(1), py::int_(1), py::int_(2)), py::int_(0),
    fnCreate(py::int_(2), py::int_(3), py::int_(4)));
  GuardItemPtr gCooTensor1 = GuardEqual(std::make_shared<ConstTrace>(cootensorVal1.ptr(), 0), true, 0);
  GuardItemPtr gCooTensor2 = GuardEqual(std::make_shared<ConstTrace>(cootensorVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gCooTensor1->Check(cootensorVal1.ptr()));
  ASSERT_FALSE(gCooTensor1->Check(cootensorVal2.ptr()));
  ASSERT_TRUE(gCooTensor2->Check(cootensorVal1.ptr()));
  ASSERT_FALSE(gCooTensor2->Check(cootensorVal2.ptr()));
}

static void CheckGuardEqualCSRTensor() {
  // test csrtensor
  // indptr = Tensor([0, 1, 2], dtype=mindspore.int32)
  // indices = Tensor([0, 1], dtype=mindspore.int32)
  // values = Tensor([1, 2], dtype=mindspore.float32)
  // shape = (2, 4)
  // return CSRTensor(indptr, indices, values, shape)
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object csrtensorVal1 = fnCreate(py::int_(17),
    fnCreate(py::int_(1), py::int_(0), py::int_(1), py::int_(2)),
    fnCreate(py::int_(1), py::int_(0), py::int_(1)),
    fnCreate(py::int_(1), py::int_(1), py::int_(2)), py::int_(1),
    fnCreate(py::int_(2), py::int_(2), py::int_(4)));
  py::object csrtensorVal2 = fnCreate(py::int_(17),
    fnCreate(py::int_(1), py::int_(0), py::int_(1), py::int_(2)),
    fnCreate(py::int_(1), py::int_(0), py::int_(1)),
    fnCreate(py::int_(1), py::int_(2), py::int_(2)), py::int_(1),
    fnCreate(py::int_(2), py::int_(2), py::int_(4)));
  GuardItemPtr gCsrTensor1 = GuardEqual(std::make_shared<ConstTrace>(csrtensorVal1.ptr(), 0), true, 0);
  GuardItemPtr gCsrTensor2 = GuardEqual(std::make_shared<ConstTrace>(csrtensorVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gCsrTensor1->Check(csrtensorVal1.ptr()));
  ASSERT_FALSE(gCsrTensor1->Check(csrtensorVal2.ptr()));
  ASSERT_TRUE(gCsrTensor2->Check(csrtensorVal1.ptr()));
  ASSERT_FALSE(gCsrTensor2->Check(csrtensorVal2.ptr()));
}

static void CheckGuardEqualPrimitive() {
  // test primitive
  // return P.Conv2D(1, 6, pad_mode='same', pad=0)
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object primitiveVal1 = fnCreate(py::int_(18), py::int_(1), py::int_(6), py::int_(0));
  py::object primitiveVal2 = fnCreate(py::int_(18), py::int_(1), py::int_(6), py::int_(1));
  GuardItemPtr gPrimitive1 = GuardEqual(std::make_shared<ConstTrace>(primitiveVal1.ptr(), 0), true, 0);
  GuardItemPtr gPrimitive2 = GuardEqual(std::make_shared<ConstTrace>(primitiveVal1.ptr(), 0), true, INT_MAX);
  ASSERT_TRUE(gPrimitive1->Check(primitiveVal1.ptr()));
  ASSERT_TRUE(gPrimitive1->Check(primitiveVal2.ptr()));
  ASSERT_TRUE(gPrimitive2->Check(primitiveVal1.ptr()));
  ASSERT_FALSE(gPrimitive2->Check(primitiveVal2.ptr()));
}

static void CheckGuardEqualCell() {
  // test cell
  // nn.Conv2d(120, 240, 4, has_bias=False, weight_init='normal')
  py::function fnCreate = python_adapter::GetPyFn("gtest_input.pipeline.graph_jit.guard_test", "create_object");
  py::object cellVal1 = fnCreate(py::int_(19), py::int_(120), py::int_(240), py::int_(4));
  py::object cellVal2 = fnCreate(py::int_(19), py::int_(120), py::int_(240), py::int_(5));
  GuardItemPtr gCell1 = GuardEqual(std::make_shared<ConstTrace>(cellVal1.ptr(), 0), true, 0);
  GuardItemPtr gCell2 = GuardEqual(std::make_shared<ConstTrace>(cellVal1.ptr(), 0), true, 0);
  ASSERT_TRUE(gCell1->Check(cellVal1.ptr()));
  ASSERT_FALSE(gCell1->Check(cellVal2.ptr()));
  ASSERT_TRUE(gCell2->Check(cellVal1.ptr()));
  ASSERT_FALSE(gCell2->Check(cellVal2.ptr()));
}

void test_guard() {
  CheckGuardId();
  CheckGuardType();
  CheckGuardAttr();
  CheckGuardEqualInt();
  CheckGuardEqualFloat();
  CheckGuardEqualBool();
  CheckGuardEqualBytes();
  CheckGuardEqualString();
  CheckGuardEqualList();
  CheckGuardEqualTuple();
  CheckGuardEqualSet();
  CheckGuardEqualFrozenSet();
  CheckGuardEqualDict();
  CheckGuardEqualComplex();
  CheckGuardEqualSlice();
  CheckGuardEqualFunction();
  CheckGuardEqualMethod();
  CheckGuardEqualNumpy();
  CheckGuardEqualDType();
  CheckGuardEqualMapTensor();
  CheckGuardEqualTensor();
  CheckGuardEqualParamInfo();
  CheckGuardEqualMetaTensor();
  CheckGuardEqualROWTensor();
  CheckGuardEqualCOOTensor();
  CheckGuardEqualCSRTensor();
  CheckGuardEqualPrimitive();
  CheckGuardEqualCell();
}

} // graph
} // jit
} // mindspore

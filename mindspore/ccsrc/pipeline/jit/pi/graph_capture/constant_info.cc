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
#include "pipeline/jit/pi/graph_capture/constant_info.h"
#include <set>
#include <vector>
#include <utility>
#include <functional>
#include "pipeline/jit/pi/pydef.h"
#include "pipeline/jit/pi/graph_capture/node.h"
#include "pipeline/jit/pi/graph_capture/graph.h"

namespace mindspore {
namespace pijit {

constexpr const char kAttrShape[] = "shape";
constexpr const char kAttrDType[] = "dtype";
constexpr const char kAttrNDim[] = "ndim";

// only primitive
class TupleTensorConstantInfo : public ConstantInfo {
 public:
  TupleTensorConstantInfo() { set_type(&PyTuple_Type); }
  bool IsSpecialTuple() const override { return true; }

  void SetElements(std::vector<std::unique_ptr<ConstantInfo>> &&e) {
    elements_ = std::move(e);
    set_len(elements_.size());
  }
  const auto &elements() const { return elements_; }

  std::string ToString() const override {
    std::stringstream s;
    s << this->ConstantInfo::ToString();
    s << "elements=( ";
    for (const auto &i : elements_) {
      s << i->ToString() << ", ";
    }
    s << " )";
    return s.str();
  }

 private:
  std::vector<std::unique_ptr<ConstantInfo>> elements_;
};

void ConstantInfo::set_value(const py::object &op) {
  value_ = op;
  if (op.ptr() == nullptr) {
    return;
  }
  set_type(Py_TYPE(op.ptr()));
  if (type() == &PyTuple_Type) {
    set_len(PyTuple_GET_SIZE(op.ptr()));
  }
  if (type() == &PyList_Type) {
    set_len(PyList_GET_SIZE(op.ptr()));
  }
}

void ConstantInfo::SetAttr(const std::string &key, const py::object &value) {
  if (value.ptr() != nullptr) {
    attrs_[key] = value;
  } else {
    attrs_.erase(key);
  }
}

void ConstantInfo::Merge(ConstantInfo *info) {
  if (info == nullptr) {
    return;
  }
  if (info->value().ptr() != nullptr) {
    this->set_value(info->value());
  } else if (info->type() != nullptr) {
    this->set_type(info->type());
  }
  if (info->len() != -1) {
    this->set_len(info->len());
  }
  attrs_.merge(info->attrs_);
}

static std::string LimitString(const std::string &s) {
  const size_t limit = 120;
  return s.size() < limit ? s : s + "...";
}

std::string ConstantInfo::ToString() const {
  std::stringstream s;
  if (type() != nullptr) {
    s << "type=" << (type()->tp_name ? type()->tp_name : "<unnamed>") << ", ";
  }
  if (value().ptr() != nullptr) {
    s << "value=" << LimitString(py::str(value().ptr())) << ", ";
  }
  if (len() != -1) {
    s << "len=" << len() << ", ";
  }
  for (const auto &i : attrs_) {
    s << i.first << "=" << LimitString(py::str(i.second.ptr())) << ", ";
  }
  return s.str();
}

class ConstantInfoCollector {
 public:
  explicit ConstantInfoCollector(ConstantInfo *info) : src_info_(info) { MS_EXCEPTION_IF_NULL(info); }
  void set_res_info(const py::object &res) { res_info_ = res; }
  virtual std::unique_ptr<ConstantInfo> BinaryMath(ConstantInfo *r_cnst, int opcode) { return nullptr; }
  virtual std::unique_ptr<ConstantInfo> UnaryMath(int opcode) { return nullptr; }
  virtual std::unique_ptr<ConstantInfo> GetItem(ConstantInfo *key) { return nullptr; }
  virtual std::unique_ptr<ConstantInfo> GetAttr(const std::string &name) {
    const auto &m = src_info_->attrs();
    auto iter = m.find(name);
    if (iter == m.end()) {
      return nullptr;
    }
    auto info = std::make_unique<ConstantInfo>();
    info->set_value(iter->second);
    return info;
  }

 protected:
  const ConstantInfo *src_info_;
  py::object res_info_;
};

class TensorInfoCollector : public ConstantInfoCollector {
 public:
  explicit TensorInfoCollector(ConstantInfo *info) : ConstantInfoCollector(info) {}
  std::unique_ptr<ConstantInfo> BinaryMath(ConstantInfo *r_cnst, int opcode) override {
    if (r_cnst == nullptr || res_info_.ptr() == nullptr) {
      return nullptr;
    }
    auto l_cnst = src_info_;
    auto info = std::make_unique<ConstantInfo>();
    info->set_type(Py_TYPE(res_info_.ptr()));
    bool cnst_shape = l_cnst->HasAttr(kAttrShape) && r_cnst->HasAttr(kAttrShape);
    bool cnst_dtype = l_cnst->HasAttr(kAttrDType) && r_cnst->HasAttr(kAttrDType);
    bool cnst_value = r_cnst->value().ptr() != nullptr;
    if (cnst_shape || cnst_dtype || cnst_value) {
      info->SetAttr(kAttrShape, res_info_.attr(kAttrShape));
      info->SetAttr(kAttrDType, res_info_.attr(kAttrDType));
    }
    return info;
  }
  std::unique_ptr<ConstantInfo> UnaryMath(int opcode) override {
    if (res_info_.ptr() == nullptr) {
      return nullptr;
    }
    auto info = std::make_unique<ConstantInfo>();
    info->set_type(Py_TYPE(res_info_.ptr()));
    if (src_info_->HasAttr(kAttrShape) || src_info_->HasAttr(kAttrDType)) {
      info->SetAttr(kAttrShape, res_info_.attr(kAttrShape));
      info->SetAttr(kAttrDType, res_info_.attr(kAttrDType));
    }
    return info;
  }
  std::unique_ptr<ConstantInfo> GetAttr(const std::string &name) override {
    static const std::set<std::string> constant_type = {
      kAttrShape, kAttrNDim, "size", "H", "mH", "T", "mT",
    };
    auto info = this->ConstantInfoCollector::GetAttr(name);
    if (res_info_.ptr() == nullptr) {
      return info;
    }
    if (name == kAttrNDim && src_info_->HasAttr(kAttrShape)) {
      info = info == nullptr ? std::make_unique<ConstantInfo>() : std::move(info);
      info->set_value(res_info_);
      return info;
    }
    if (constant_type.find(name) != constant_type.end()) {
      info = info == nullptr ? std::make_unique<ConstantInfo>() : std::move(info);
      info->set_type(Py_TYPE(res_info_.ptr()));
      return info;
    }
    return info;
  }
  std::unique_ptr<ConstantInfo> GetItem(ConstantInfo *key) override { return BinaryMath(key, BINARY_SUBSCR); };
};

class TupleListInfoCollector : public ConstantInfoCollector {
 public:
  explicit TupleListInfoCollector(ConstantInfo *info) : ConstantInfoCollector(info) {}
  std::unique_ptr<ConstantInfo> BinaryMath(ConstantInfo *unused, int opcode) override {
    auto info = std::make_unique<ConstantInfo>();
    if (res_info_.ptr() != nullptr) {
      info->set_type(Py_TYPE(res_info_.ptr()));
    } else if (opcode != COMPARE_OP) {
      info->set_type(src_info_->type());
    }
    return info;
  }
  std::unique_ptr<ConstantInfo> UnaryMath(int opcode) override {
    if (opcode == UNARY_NOT && src_info_->len() != -1) {
      auto info = std::make_unique<ConstantInfo>();
      info->set_value(res_info_);
      return info;
    }
    return nullptr;
  }
  std::unique_ptr<ConstantInfo> GetItem(ConstantInfo *key) override {
    if (key == nullptr) {
      return nullptr;
    }
    if (key->type() == &PySlice_Type) {
      auto info = std::make_unique<ConstantInfo>();
      info->set_type(src_info_->type());
      return info;
    }
    if (!src_info_->IsSpecialTuple()) {
      return nullptr;
    }
    PyObject *index_object = key->value().ptr();
    if (index_object == nullptr || !PyLong_CheckExact(index_object)) {
      return nullptr;
    }
    size_t i = PyLong_AsSize_t(index_object);
    auto src = static_cast<const TupleTensorConstantInfo *>(src_info_);
    if (i >= src->elements().size() || src->elements()[i] == nullptr) {
      return nullptr;
    }
    auto info = std::make_unique<ConstantInfo>();
    *info = *src->elements()[i];
    return info;
  }
};

static std::unique_ptr<ConstantInfoCollector> CreateConstantInfoCollector(const std::unique_ptr<ConstantInfo> &src) {
  if (src == nullptr || src->type() == nullptr) {
    return nullptr;
  }
  AObject::Type type = AObject::GetPyType(src->type());
  if (type == AObject::kTypeTensor || type == AObject::kTypeStubTensor) {
    return std::make_unique<TensorInfoCollector>(src.get());
  }
  if (type == AObject::kTypeTuple || type == AObject::kTypeList) {
    return std::make_unique<TupleListInfoCollector>(src.get());
  }
  return nullptr;
}

static void MakeConstantIsOp(ValueNode *node) {
  const auto &l_cnst = node->input(0)->GetConstantInfo();
  const auto &r_cnst = node->input(1)->GetConstantInfo();
  bool no_cnst = l_cnst == nullptr || r_cnst == nullptr || l_cnst->type() == nullptr || r_cnst->type() == nullptr;
  // if type not equal, IS_OP always False
  node->SetConstantValue(!no_cnst && l_cnst->type() != r_cnst->type());
}

static void MakeTypeConstantInfo(ValueNode *node) {
  if (node->IsConstantValue()) {
    return;
  }
  Opcode opcode(node->GetOpcode());
  if (opcode == IS_OP) {
    MakeConstantIsOp(node);
    return;
  }
  if (node->getInputs().size() < 1) {
    return;
  }
  int src_index = 0;
  if (opcode.IsBinaryMath()) {
    auto l = node->input(0)->GetVobj()->GetType();
    auto r = node->input(1)->GetVobj()->GetType();
    src_index = l == AObject::kTypeTensor ? 0 : (r == AObject::kTypeTensor ? 1 : 0);
  }
  auto collector = CreateConstantInfoCollector(node->input(src_index)->GetConstantInfo());
  if (collector == nullptr) {
    return;
  }
  if (node->GetVobj() != nullptr) {
    collector->set_res_info(node->GetVobj()->GetPyObject());
  }
  std::unique_ptr<ConstantInfo> info;
  if (opcode.IsUnaryMath()) {
    info = collector->UnaryMath(opcode);
  } else if (opcode == LOAD_ATTR) {
    info = collector->GetAttr(node->GetName());
  } else if (opcode == BINARY_SUBSCR) {
    info = collector->GetItem(node->input(1)->GetConstantInfo().get());
  } else if (opcode.IsBinaryMath()) {
    int right_binary_index = src_index == 0 ? 1 : 0;
    info = collector->BinaryMath(node->input(right_binary_index)->GetConstantInfo().get(), opcode);
  }
  if (info != nullptr) {
    node->MakeConstantInfo()->Merge(info.get());
  }
}

bool IsConstantValue(ValueNode *node) {
  static const std::set<int> support_constant_op = {
    BINARY_SUBSCR, COMPARE_OP, IS_OP,     CONTAINS_OP, LOAD_ATTR,           LIST_TO_TUPLE,
    BUILD_TUPLE,   BUILD_LIST, BUILD_MAP, BUILD_SLICE, BUILD_CONST_KEY_MAP,
  };
  const std::vector<ValueNode *> &inputs = node->getInputs();
  int op = node->GetOpcode();
  Opcode code_info(op);
  if (code_info.HasConst()) {
    return true;
  }
  auto iter = std::find_if_not(inputs.begin(), inputs.end(), [](ValueNode *i) { return i->IsConstantValue(); });
  if (iter != inputs.end()) {
    return false;
  }
  if (support_constant_op.find(op) != support_constant_op.end()) {
    return true;
  }
  if (code_info.IsBinaryMath()) {
    if (code_info.MayDelete()) {
      return true;
    }
    return CheckConstPyObject(node->GetVobj()->GetPyObject().ptr());
  }
  return false;
}

static void MakeConstantFold(ValueNode *node) { node->SetConstantValue(IsConstantValue(node)); }

static void MakeCodeConstantInfo(ValueNode *node) {
  static const std::map<int, PyTypeObject *> constant_type = {
    {BUILD_TUPLE, &PyTuple_Type},    {BUILD_LIST, &PyList_Type},        {BUILD_SET, &PySet_Type},
    {BUILD_MAP, &PyDict_Type},       {BUILD_SLICE, &PySlice_Type},      {BUILD_CONST_KEY_MAP, &PyDict_Type},
    {BUILD_STRING, &PyUnicode_Type}, {LIST_TO_TUPLE, &PyTuple_Type},    {IS_OP, Py_TYPE(Py_True)},
    {CONTAINS_OP, Py_TYPE(Py_True)}, {MAKE_FUNCTION, &PyFunction_Type},
  };
  static const std::set<int> constant_len = {BUILD_TUPLE, BUILD_LIST, BUILD_SET, BUILD_MAP, BUILD_CONST_KEY_MAP};

  if (node->IsConstantValue()) {
    return;
  }

  int opcode = node->GetOpcode();
  int oparg = node->GetOparg();
  PyTypeObject *tp = nullptr;
  Py_ssize_t len = -1;
  auto iter1 = constant_type.find(opcode);
  if (iter1 != constant_type.end()) {
    tp = iter1->second;
  }
  if (constant_len.find(opcode) != constant_len.end()) {
    len = oparg;
  }
  if (tp != nullptr || len != -1) {
    node->MakeConstantInfo()->set_type(tp);
    node->MakeConstantInfo()->set_len(len);
  }
}

static void MakeSpecificConstantInfo(ValueNode *node) {
  if (!node) {
    return;
  }
  // os.environ
  if (node->GetOpcode() == LOAD_ATTR && node->input(0)->GetVobj() &&
      node->input(0)->GetVobj()->GetType() == AObject::kTypeModule && node->input(0)->GetVobj()->GetPyObject().ptr()) {
    auto module_obj = node->input(0)->GetVobj()->GetPyObject().ptr();
    const std::string &name = node->GetName();
    const char *module_name = PyModule_GetName(module_obj);
    if (module_name == nullptr) {
      PyErr_Clear();
      return;
    }
    if (strncmp(module_name, "os", 2) == 0 && name == "environ") {
      auto env_obj = PyObject_GetAttrString(module_obj, "environ");
      node->SetConstantValue(true);
      node->MakeConstantInfo()->set_value(env_obj);
      node->SetOpcode(LOAD_CONST);
      node->SetOparg(-1);
      node->ClearInputs();
      return;
    }
  }
}

void ConstantInfo::CollectConstantInfo(ValueNode *node) {
  MakeConstantFold(node);
  MakeCodeConstantInfo(node);
  MakeTypeConstantInfo(node);
  MakeSpecificConstantInfo(node);
}

void MakeConstantInfoOfPrimScalarToTensor(CallNode *node) {
  node->MakeConstantInfo()->SetAttr(kAttrShape, py::tuple());
}

void MakeConstantInfoOfPrimCast(CallNode *node) {
  ValueNode *dtype = node->input(2);
  if (dtype->GetConstantInfo() != nullptr) {
    node->MakeConstantInfo()->SetAttr(kAttrDType, dtype->GetConstantInfo()->value());
  } else {
    node->MakeConstantInfo()->SetAttr(kAttrDType, py::object());
   }
}

void MakeConstantInfoOfPrimIsShapeUnKnown(CallNode *node) {
  // primitive IsShapeUnKnown only accept tuple and list, pynative mode it's always False
  node->SetVobj(AObject::Convert(Py_False));
  node->SetConstantValue(true);
}

static void MakeConvertToMsTensorInfo(CallNode *node) {
  const auto &cnst = node->input(1)->GetConstantInfo();
  if (cnst == nullptr) {
    return;
  }
  *node->MakeConstantInfo() = *cnst;
}

static void MakeReshapeInfo(CallNode *node) {
  const auto &shape_cnst = node->input(2)->GetConstantInfo();
  if (shape_cnst == nullptr || shape_cnst->value().ptr() == nullptr) {
    return;
  }
  const auto &cnst_info = node->input(1)->GetConstantInfo();

  PyObject *out_shape = shape_cnst->value().ptr();
  PyObject **begin = PyList_Check(out_shape) ? &PyList_GET_ITEM(out_shape, 0) : &PyTuple_GET_ITEM(out_shape, 0);
  PyObject **end = begin + (PyList_Check(out_shape) ? PyList_GET_SIZE(out_shape) : PyTuple_GET_SIZE(out_shape));
  bool is_dynamic_shape = std::any_of(begin, end, [](PyObject *op) { return PyLong_AsLong(op) == -1; });
  bool is_constant_shape = !is_dynamic_shape || (cnst_info != nullptr && cnst_info->HasAttr(kAttrShape));
  if (is_constant_shape) {
    py::object cnst_shape = node->GetVobj()->GetPyObject().attr(kAttrShape);
    node->MakeConstantInfo()->SetAttr(kAttrShape, cnst_shape);
  } else if (node->GetConstantInfo() != nullptr) {
    node->GetConstantInfo()->SetAttr(kAttrShape, py::object());
  }
}

static const std::map<std::string, void (*)(CallNode *)> &GetConstantPrimitiveMap() {
  static const auto TensorAttrPrim = [](CallNode *node, const std::string &name) {
    const auto &src = node->input(1)->GetConstantInfo();
    if (src != nullptr) {
      TensorInfoCollector cl(src.get());
      if (node->GetVobj() != nullptr) {
        cl.set_res_info(node->GetVobj()->GetPyObject());
      }
      const auto &res = cl.GetAttr(name);
      if (res != nullptr) {
        node->MakeConstantInfo()->Merge(res.get());
      }
    }
  };

  static const std::map<std::string, void (*)(CallNode *)> cnst_prim = {
    {"ScalarToTensor", MakeConstantInfoOfPrimScalarToTensor},
    {"Cast", MakeConstantInfoOfPrimCast},
    {"IsShapeUnKnown", MakeConstantInfoOfPrimIsShapeUnKnown},
    {"Reshape", MakeReshapeInfo},
    {"Shape", [](CallNode *node) { TensorAttrPrim(node, kAttrShape); }},
    {"DType", [](CallNode *node) { TensorAttrPrim(node, kAttrDType); }},
    {"Rank", [](CallNode *node) { TensorAttrPrim(node, kAttrNDim); }},
    {"ConvertToMsTensor", MakeConvertToMsTensorInfo},
    {"ConvertToAdapterTensor", MakeConvertToMsTensorInfo},
  };
  return cnst_prim;
}

static void MakeTupleTensorConstant(PyObject *tuple_tensor, std::vector<std::unique_ptr<ConstantInfo>> *elements) {
  Py_ssize_t size = PyTuple_GET_SIZE(tuple_tensor);
  for (Py_ssize_t i = 0; i < size; ++i) {
    PyObject *item = PyTuple_GET_ITEM(tuple_tensor, i);
    auto cnst = std::make_unique<ConstantInfo>();
    cnst->set_type(Py_TYPE(item));
    cnst->SetAttr(kAttrShape, py::getattr(item, kAttrShape));
    cnst->SetAttr(kAttrDType, py::getattr(item, kAttrDType));
    elements->push_back(std::move(cnst));
  }
}

static void MakePrimitiveConstantInfo(CallNode *node) {
  const auto &cnst = node->MakeConstantInfo();
  AObject *info = node->GetVobj();
  py::object prim = node->input(0)->GetVobj()->GetPyObject();
  if (info->GetType() == AObject::kTypeTensor) {
    cnst->SetAttr(kAttrShape, info->GetPyObject().attr(kAttrShape));
    cnst->SetAttr(kAttrDType, info->GetPyObject().attr(kAttrDType));
    return;
  }

  auto CheckNumber = [](AObject::Type type) { return type == AObject::kTypeInt || type == AObject::kTypeFloat; };
  auto CheckVector = [](AObject::Type type) { return type == AObject::kTypeTuple || type == AObject::kTypeList; };
  if (!CheckVector(info->GetType())) {
    if (CheckNumber(info->GetType())) {
      node->SetConstantValue(true);
    }
    return;
  }

  auto type = static_cast<AbstractTuple *>(info)->GetElementType();
  if (type == AObject::kTypeTensor) {
    py::object value = node->GetVobj()->GetPyObject();
    std::vector<std::unique_ptr<ConstantInfo>> elements;
    MakeTupleTensorConstant(value.ptr(), &elements);
    auto new_cnst = std::make_unique<TupleTensorConstantInfo>();
    new_cnst->SetElements(std::move(elements));
    node->SetConstantInfo(std::move(new_cnst));
  } else if (CheckNumber(type)) {
    node->SetConstantValue(true);
  }
}

static bool CheckConstantPrimitiveInput(ValueNode *node) {
  const auto &cnst = node->GetConstantInfo();
  if (cnst == nullptr) {
    return false;
  }
  if (cnst->value().ptr()) {
    return true;
  }
  AObject::Type type = node->GetVobj()->GetType();
  if (type == AObject::kTypeTensor) {
    return cnst->HasAttr(kAttrShape) && cnst->HasAttr(kAttrDType);
  }
  if (type == AObject::kTypeTuple || type == AObject::kTypeList) {
    if (cnst->IsSpecialTuple()) {
      return true;
    }
    if (node->GetOpcode() == BUILD_TUPLE || node->GetOpcode() == BUILD_LIST) {
      return std::all_of(node->getInputs().begin(), node->getInputs().end(), CheckConstantPrimitiveInput);
    }
  }
  return cnst->value().ptr() != nullptr;
}

static void MakePrimitiveConstantInfoCommon(CallNode *node) {
  AObject *info = node->GetVobj();
  if (info == nullptr || info->GetPyObject().ptr() == nullptr) {
    return;
  }
  // assume primitive return type is always constant !!!
  const auto &new_cnst = node->MakeConstantInfo();
  new_cnst->set_type(info->GetTypeObject());

  // check all inputs tensor shape is constant, other inputs is constant
  if (std::all_of(node->getInputs().begin(), node->getInputs().end(), CheckConstantPrimitiveInput)) {
    MakePrimitiveConstantInfo(node);
  }
}

void ConstantInfo::CollectPrimitiveConstantInfo(CallNode *node) {
  MakePrimitiveConstantInfoCommon(node);

  AObject *callable_info = node->input(0)->GetVobj();
  if (callable_info->GetType() != AObject::kTypePrimitive) {
    return;
  }

  std::string prim_key = callable_info->GetPyObject().attr("name").cast<std::string>();
  auto iter = GetConstantPrimitiveMap().find(prim_key);
  if (iter != GetConstantPrimitiveMap().end()) {
    iter->second(node);
  }
}

static bool CheckConstantLen(ValueNode *node) {
  const auto &cnst = node->input(1)->GetConstantInfo();
  if (cnst == nullptr || cnst->len() == -1) {
    return false;
  }
  PyObject *len = node->GetVobj() ? node->GetVobj()->GetPyObject().ptr() : nullptr;
  if (len != nullptr) {
    MS_EXCEPTION_IF_CHECK_FAIL(cnst->len() == PyLong_AsSsize_t(len), "error constant len");
  } else {
    node->SetVobj(AObject::Convert(py::int_(cnst->len()).ptr()));
  }
  return true;
}

static bool CheckConstantInstanceCheck(ValueNode *node) {
  const auto &c1 = node->input(1)->GetConstantInfo();
  bool cnst = c1 != nullptr && c1->type() != nullptr;
  constexpr int second_arg = 2;
  return cnst && node->input(second_arg)->IsConstantValue();
}

static const std::map<PyCFunction, bool (*)(ValueNode *)> &GetConstantBuiltinFuncMap() {
  using Handler = bool (*)(ValueNode *);
  static std::map<PyCFunction, Handler> cnst_func = {};
  static auto func_map_init = [](const char *func_name, Handler handler) {
    auto func = PyDict_GetItemString(PyEval_GetBuiltins(), func_name);
    auto cfunc = PyCFunction_GET_FUNCTION(func);
    cnst_func.insert({cfunc, handler});
  };
  if (!cnst_func.empty()) {
    return cnst_func;
  }
  func_map_init("len", CheckConstantLen);
  func_map_init("isinstance", CheckConstantInstanceCheck);
  return cnst_func;
}

void ConstantInfo::CollectBuiltinFuncConstantInfo(CallNode *node) {
  MS_EXCEPTION_IF_NULL(node->input(0)->GetVobj()->GetPyObject().ptr());
  PyObject *func = node->input(0)->GetVobj()->GetPyObject().ptr();
  if (PyMethod_Check(func)) {
    func = PyMethod_GET_FUNCTION(func);
  }
  MS_EXCEPTION_IF_CHECK_FAIL(PyCFunction_Check(func), "must be builtin function or method");
  PyCFunction cfunc = PyCFunction_GET_FUNCTION(func);

  auto iter = GetConstantBuiltinFuncMap().find(cfunc);
  if (iter == GetConstantBuiltinFuncMap().end()) {
    return;
  }
  if (iter->second(node)) {
    node->SetConstantValue(true);
  }
}

}  // namespace pijit
}  // namespace mindspore

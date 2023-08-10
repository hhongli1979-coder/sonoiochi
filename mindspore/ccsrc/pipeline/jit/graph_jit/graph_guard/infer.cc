#include <map>
#include "infer.h"
#include "pipeline/jit/ps/static_analysis/static_analysis.h"
#include "include/common/utils/convert_utils_py.h"
#include "ir/anf.h"
#include "abstract/ops/primitive_infer_map.h"
#include "pybind_api/ir/primitive_py.h"
#include "pipeline/jit/graph_jit/utils/utils.h"
#include "utils/flags.h"

namespace mindspore {

namespace parse {
extern bool ConvertData(const py::object &obj, mindspore::ValuePtr *data, bool use_signature,
                        const mindspore::TypePtr &dtype, bool forbid_reuse);
}

namespace abstract {
extern mindspore::abstract::AbstractBasePtr ToAbstract(const mindspore::ValuePtr &value,
                                                       const mindspore::abstract::AnalysisContextPtr &context,
                                                       const mindspore::abstract::AnfNodeConfigPtr &conf);
extern std::optional<StandardPrimitiveImplReg> GetPrimitiveInferImpl(const PrimitivePtr &primitive);
}  // namespace abstract

namespace jit {
namespace graph {

static InferEnginePtr g_pInferEngine = nullptr;

InferEnginePtr InferEngine::GetInstance() {
  if (g_pInferEngine == nullptr) {
    g_pInferEngine = std::shared_ptr<InferEngine>(new InferEngine());
  }
  if (g_pInferEngine->Init()) {
    return g_pInferEngine;
  } else {
    return nullptr;
  }
}

InferEngine::InferEngine() {}

static PyObject *g_ms_module = NULL;
static PyObject *g_ms_type = NULL;
static PyObject *g_tensor_type = NULL;

static bool InitMsModule() {
  if (g_ms_module == NULL) {
    g_ms_module = PyImport_ImportModule("mindspore._c_expression");
  }
  return g_ms_module != NULL && g_ms_module != Py_None;
}

static bool InitMsType() {
  if (g_ms_type == NULL) {
    g_ms_type = PyImport_ImportModule("mindspore.common.dtype");
  }
  return g_ms_type != NULL && g_ms_type != Py_None;
}

static bool InitMsTensor() {
  if (g_tensor_type == NULL && InitMsModule()) {
    g_tensor_type = PyObject_GetAttrString(g_ms_module, "MetaTensor");
  }
  return g_tensor_type != NULL && g_tensor_type != Py_None && PyType_Check(g_tensor_type);
}

bool InferEngine::Init() {
  if (!bInited) {
    bInited = InitMsModule() && InitMsType() && InitMsTensor();
  }
  return bInited;
}

bool InferEngine::Deinit() {
  if (bInited) {
    if (!g_tensor_type) {
      Py_DECREF(g_tensor_type);
    }
    if (!g_ms_type) {
      Py_DECREF(g_ms_type);
    }
    if (!g_ms_module) {
      Py_DECREF(g_ms_module);
    }
    bInited = false;
  }
  return bInited;
}

static std::map<mindspore::TypeId, std::string> g_type2attr = {
  {mindspore::kNumberTypeBool, "bool_"},          {mindspore::kNumberTypeInt, "int_"},
  {mindspore::kNumberTypeInt4, "int_"},           {mindspore::kNumberTypeInt8, "int8"},
  {mindspore::kNumberTypeInt16, "int16"},         {mindspore::kNumberTypeInt32, "int32"},
  {mindspore::kNumberTypeInt64, "int64"},         {mindspore::kNumberTypeUInt, "uint"},
  {mindspore::kNumberTypeUInt8, "uint8"},         {mindspore::kNumberTypeUInt16, "uint16"},
  {mindspore::kNumberTypeUInt32, "uint32"},       {mindspore::kNumberTypeUInt64, "uint64"},
  {mindspore::kNumberTypeFloat, "float_"},        {mindspore::kNumberTypeFloat16, "float16"},
  {mindspore::kNumberTypeFloat32, "float32"},     {mindspore::kNumberTypeFloat64, "float64"},
  {mindspore::kNumberTypeDouble, "float64"},      {mindspore::kNumberTypeComplex, "complex128"},
  {mindspore::kNumberTypeComplex64, "complex64"}, {mindspore::kNumberTypeComplex128, "complex128"},
};

static py::object CreateMetaTensor(const ShapeVector &shape, const mindspore::TypePtr &type) {
  if (InferEngine::GetInstance() != nullptr) {
    mindspore::TypePtr elemType;
    if (type->isa<mindspore::TensorType>()) {
      elemType = type->cast<mindspore::TensorTypePtr>()->element();
    } else {
      elemType = type;
    }
    PyObject *dtype = nullptr;
    if (g_type2attr.find(elemType->type_id()) != g_type2attr.end()) {
      dtype = PyObject_GetAttrString(g_ms_type, g_type2attr[elemType->type_id()].c_str());
    }
    if (dtype == nullptr) {
      MS_LOG(EXCEPTION) << "Cannot find suitable type for " << type->ToString();
      return py::cast<py::object>(nullptr);
    }
    PyObject *listShape = PyList_New(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      py::int_ ss(shape[i]);
      PyList_SetItem(listShape, i, ss.ptr());
      Py_INCREF(ss.ptr());
    }
    PyObject *tupleArgs = PyTuple_New(2);
    PyTuple_SetItem(tupleArgs, 0, dtype);
    PyTuple_SetItem(tupleArgs, 1, listShape);
    PyObject *tensor = PyObject_Call(g_tensor_type, tupleArgs, NULL);
    Py_DECREF(tupleArgs);
    if (py::isinstance<mindspore::tensor::MetaTensor>(tensor)) {
      auto pyObj = py::reinterpret_steal<py::object>(tensor);
      mindspore::tensor::MetaTensorPtr tensor_ptr = pyObj.cast<mindspore::tensor::MetaTensorPtr>();
      return pyObj;
    }
  }
  return py::cast<py::object>(nullptr);
}

static py::object CreateMetaTensor(const mindspore::abstract::ShapePtr &shape, const mindspore::TypePtr &type) {
  return CreateMetaTensor(shape->shape(), type);
}

static py::object CreateScalar(const mindspore::TypePtr &type) {
  switch (type->type_id()) {
    case mindspore::kNumberTypeBool:
      return py::bool_();
    case mindspore::kNumberTypeInt:
    case mindspore::kNumberTypeInt4:
    case mindspore::kNumberTypeInt8:
    case mindspore::kNumberTypeInt16:
    case mindspore::kNumberTypeInt32:
    case mindspore::kNumberTypeInt64:
      return py::int_();
    case mindspore::kNumberTypeUInt:
    case mindspore::kNumberTypeUInt8:
    case mindspore::kNumberTypeUInt16:
    case mindspore::kNumberTypeUInt32:
    case mindspore::kNumberTypeUInt64:
      return py::int_();
    case mindspore::kNumberTypeFloat:
    case mindspore::kNumberTypeFloat16:
    case mindspore::kNumberTypeFloat32:
    case mindspore::kNumberTypeFloat64:
      return py::float_();
    case mindspore::kNumberTypeDouble:
      return py::float_();
    case mindspore::kNumberTypeComplex:
    case mindspore::kNumberTypeComplex64:
    case mindspore::kNumberTypeComplex128:
      return py::reinterpret_steal<py::object>(PyComplex_FromDoubles(0.0, 0.0));
    default:
      return py::cast<py::object>(nullptr);
  }
}

static py::object MakeObjectFromAbstract(const mindspore::abstract::BaseShapePtr &base_shape,
                                         const mindspore::TypePtr &type) {
  if (base_shape->isa<mindspore::abstract::Shape>()) {
    auto shape = base_shape->cast<mindspore::abstract::ShapePtr>();
    auto shape_vec = shape->shape();
    return CreateMetaTensor(base_shape->cast<mindspore::abstract::ShapePtr>(), type);
  } else if (base_shape->isa<mindspore::abstract::NoShape>() && type->isa<mindspore::Number>()) {
    return CreateScalar(type);
  } else if (base_shape->isa<mindspore::abstract::TupleShape>() && type->isa<mindspore::Tuple>()) {
    auto shape_tuple = base_shape->cast_ptr<mindspore::abstract::TupleShape>();
    auto type_tuple = type->cast_ptr<mindspore::Tuple>();
    py::tuple tuple = py::tuple(shape_tuple->size());
    for (size_t it = 0; it < shape_tuple->size(); ++it) {
      auto tensor_it = MakeObjectFromAbstract((*shape_tuple)[it], (*type_tuple)[it]);
      Py_INCREF(tensor_it.ptr());
      PyTuple_SetItem(tuple.ptr(), it, tensor_it.ptr());
    }
    return tuple;
  } else if (base_shape->isa<mindspore::abstract::ListShape>() && type->isa<mindspore::List>()) {
    auto shape_list = base_shape->cast_ptr<mindspore::abstract::ListShape>();
    auto type_list = type->cast_ptr<mindspore::List>();
    py::list list = py::list(shape_list->size());
    for (size_t it = 0; it < shape_list->size(); ++it) {
      auto tensor_it = MakeObjectFromAbstract((*shape_list)[it], (*type_list)[it]);
      Py_INCREF(tensor_it.ptr());
      PyList_SetItem(list.ptr(), it, tensor_it.ptr());
    }
    return list;
  } else if (base_shape->isa<mindspore::abstract::NoShape>() && type->isa<mindspore::TypeNone>()) {
    // AbstractNone indicates there is no output for this CNode node.
    return py::cast<py::object>(Py_None);
  } else if (type->isa<mindspore::Monad>()) {
    // Return monad abstract if it is monad type.
    return py::cast<py::object>(nullptr);
  } else {
    MS_LOG(EXCEPTION) << "Evaluator return invalid shape " << base_shape->ToString() << " or type. "
                      << type->ToString();
    return py::cast<py::object>(nullptr);
  }
}

static py::object MakeObjectFromPyObject(const py::object &shape_obj, const py::object &type_obj) {
  if ((py::isinstance<py::list>(shape_obj) || py::isinstance<py::tuple>(shape_obj)) && py::isinstance<Type>(type_obj)) {
    auto res_vec = shape_obj.cast<ShapeVector>();
    auto res_dtype = type_obj.cast<TypePtr>();
    if (res_vec.empty() && (!res_dtype->isa<TensorType>())) {
      return CreateScalar(res_dtype);
    }
    return CreateMetaTensor(res_vec, res_dtype);
  } else if (py::isinstance<py::tuple>(shape_obj) && py::isinstance<py::tuple>(type_obj)) {
    auto typeid_tuple = type_obj.cast<py::tuple>();
    py::tuple ptr_list(typeid_tuple.size());
    for (size_t it = 0; it < typeid_tuple.size(); ++it) {
      ptr_list[it] = MakeObjectFromPyObject(shape_obj.cast<py::tuple>()[it], type_obj.cast<py::tuple>()[it]);
    }
    return ptr_list;
  } else if (py::isinstance<py::list>(shape_obj) && py::isinstance<py::list>(type_obj)) {
    auto typeid_list = type_obj.cast<py::list>();
    py::list ptr_list;
    for (size_t it = 0; it < typeid_list.size(); ++it) {
      ptr_list.append(MakeObjectFromPyObject(shape_obj.cast<py::list>()[it], type_obj.cast<py::list>()[it]));
    }
    return ptr_list;
  } else if (shape_obj.is_none() && type_obj.is_none()) {
    return py::cast<py::object>(Py_None);
  } else if (py::isinstance<Type>(type_obj) && type_obj.cast<Type *>()->isa<MonadType>()) {
    return py::cast<py::object>(nullptr);
  } else {
    MS_LOG(EXCEPTION) << "Python evaluator return invalid shape or type. " << py::str(type_obj);
  }
}

class ReprRecursionScope {
 public:
  ReprRecursionScope(PyObject *v) : v_(v), stat_(Py_ReprEnter(v_)) {}
  ~ReprRecursionScope() { Py_ReprLeave(v_); }
  PyObject *v_;
  int stat_;
};

static bool HasTensor(py::object obj) {
  ReprRecursionScope scope(obj.ptr());
  if (scope.stat_ != 0) {
    return false;
  }
  if (py::isinstance<mindspore::tensor::MetaTensor>(obj)) {
    return true;
  } else if (py::isinstance<py::list>(obj)) {
    auto list_obj = py::cast<py::list>(obj);
    if (std::any_of(list_obj.begin(), list_obj.end(),
                    [](const auto &e) { return HasTensor(py::cast<py::object>(e)); })) {
      return true;
    }
  } else if (py::isinstance<py::tuple>(obj)) {
    auto tuple_obj = py::cast<py::tuple>(obj);
    if (std::any_of(tuple_obj.begin(), tuple_obj.end(),
                    [](const auto &e) { return HasTensor(py::cast<py::object>(e)); })) {
      return true;
    }
  } else if (py::isinstance<py::dict>(obj)) {
    auto dict_obj = py::cast<py::dict>(obj);
    if (std::any_of(dict_obj.begin(), dict_obj.end(), [](const auto &e) {
          return HasTensor(py::cast<py::object>(e.first)) || HasTensor(py::cast<py::object>(e.second));
        })) {
      return true;
    }
  }
  return false;
}

// return new reference
PyObject *InferEngine::InferPrimitive(PyObject *primitive, std::vector<PyObject *> args) {
  if (!Init()) {
    return nullptr;
  }
  mindspore::abstract::AbstractBasePtrList list;
  int monad_count = 0;
  bool has_tensor = false;
  std::vector<PyObject *> arglist = args;
  std::vector<py::object> tensorlist;
  for (size_t i = 0; i < args.size(); ++i) {
    mindspore::ValuePtr converted = nullptr;
    py::object param_obj = py::reinterpret_borrow<py::object>(args[i]);
    if (IsStubTensor(param_obj)) {
      param_obj = python_adapter::CallPyObjMethod(param_obj, "stub_sync");
      arglist[i] = param_obj.ptr();
      tensorlist.push_back(param_obj);
    } else if (py::isinstance<Monad>(param_obj)) {
      monad_count++;
    }
    has_tensor = HasTensor(param_obj);
    if (!mindspore::parse::ConvertData(param_obj, &converted, false, nullptr, false)) {
      MS_LOG(EXCEPTION) << "Fail to convert the " << i << "th argument, args[" << i << "]: " << py::str(param_obj);
      break;
    }
    auto arg = mindspore::abstract::ToAbstract(converted, nullptr, nullptr);
    list.push_back(arg);
  }
  py::object adapter_obj = py::reinterpret_borrow<py::object>(primitive);
  mindspore::PrimitivePyAdapterPtr prim_adapter = adapter_obj.cast<mindspore::PrimitivePyAdapterPtr>();
  mindspore::PrimitivePyPtr prim = prim_adapter->attached_primitive();
  if (prim == nullptr) {
    prim = std::make_shared<mindspore::PrimitivePy>(adapter_obj);
    prim_adapter->set_attached_primitive(prim);
  }
  auto eval_impl = mindspore::abstract::GetPrimitiveInferImpl(prim);
  if (eval_impl->Get().get() != nullptr) {
    if (prim->name() == "Shape" && arglist.size() == 1 && py::isinstance<mindspore::tensor::MetaTensor>(arglist[0])) {
      auto pyObj = py::cast<py::object>(arglist[0]);
      auto tensor_ptr = pyObj.cast<mindspore::tensor::MetaTensorPtr>();
      auto shape = tensor_ptr->shape();
      PyObject *tuple = PyTuple_New(shape.size());
      for (size_t it = 0; it < shape.size(); ++it) {
        py::int_ ss(shape[it]);
        Py_INCREF(ss.ptr());
        PyTuple_SetItem(tuple, it, ss.ptr());
      }
      return tuple;
    } else if (prim->name() == "DType" && arglist.size() == 1 && py::isinstance<mindspore::tensor::MetaTensor>(arglist[0])) {
      auto pyObj = py::cast<py::object>(arglist[0]);
      auto tensor_ptr = pyObj.cast<mindspore::tensor::MetaTensorPtr>();
      mindspore::TypePtr type = tensor_ptr->Dtype();
      PyObject *dtype = nullptr;
      if (g_type2attr.find(type->type_id()) != g_type2attr.end()) {
        dtype = PyObject_GetAttrString(g_ms_type, g_type2attr[type->type_id()].c_str());
      } else {
        MS_LOG(EXCEPTION) << "Cannot find suitable type for " << type->ToString();
        return nullptr;
      }
      return dtype;
    } else if (prim->name() == "Rank" && arglist.size() == 1 && py::isinstance<mindspore::tensor::MetaTensor>(arglist[0])) {
      auto pyObj = py::cast<py::object>(arglist[0]);
      auto tensor_ptr = pyObj.cast<mindspore::tensor::MetaTensorPtr>();
      return PyLong_FromSize_t(tensor_ptr->shape().size());
    } else if (prim->name() == "TileSize" && arglist.size() == 3) {
      py::tuple tuple(3);
      tuple[0] = py::cast<py::object>(arglist[0]);
      tuple[1] = py::cast<py::object>(arglist[1]);
      tuple[2] = py::cast<py::object>(arglist[2]);
      PyObject *t = PyObject_Call(primitive, tuple.ptr(), nullptr);
      if (PyErr_Occurred()) {
        PyObject *et, *ev, *tb;
        PyErr_Fetch(&et, &ev, &tb);
        MS_LOG(EXCEPTION) << "Shape infer [TileSize] failed " << std::string(py::str(ev));
        PyErr_Clear();
      }
      return t;
    } else {
      mindspore::abstract::BaseShapePtr shape = eval_impl->InferShape(prim, list);
      mindspore::TypePtr type = eval_impl->InferType(prim, list);
      auto pyObj = MakeObjectFromAbstract(shape, type);
      return pyObj.inc_ref().ptr();
    }
  } else {
    if (prim->HasPyObj()) {
      auto pyObj = prim->GetPyObj();
      if (py::hasattr(adapter_obj, PY_PRIM_METHOD_INFER)) {
        py::tuple py_vals(arglist.size() - monad_count);
        for (size_t i = 0; i < arglist.size() - monad_count; ++i) {
          py_vals[i] = py::reinterpret_borrow<py::object>(arglist[i]);
        }
        py::dict output = prim->RunInfer(py_vals);
        if (output[ATTR_VALUE].is_none()) {
          auto ret = MakeObjectFromPyObject(output[ATTR_SHAPE], output[ATTR_DTYPE]);
          Py_INCREF(ret.ptr());
          return ret.ptr();
        } else {
          Py_INCREF(output[ATTR_VALUE].ptr());
          return output[ATTR_VALUE].ptr();
        }
      } else if (!has_tensor && py::hasattr(adapter_obj, PY_PRIM_METHOD_INFER_VALUE)) {
        // because tensor has no data when doing inference for type, infer_value will crash!
        py::tuple py_vals(arglist.size());
        for (size_t i = 0; i < arglist.size(); ++i) {
          py_vals[i] = py::reinterpret_borrow<py::object>(arglist[i]);
        }
        auto output = prim->RunInferValue(py_vals);
        Py_INCREF(output.ptr());
        return output.ptr();
      }
    }
    return nullptr;
  }
}

bool InferEngine::SupportInfer(PyObject *primitive) {
  if (!Init()) {
    return false;
  }
  py::object adapter_obj = py::reinterpret_borrow<py::object>(primitive);
  mindspore::PrimitivePyAdapterPtr prim_adapter = adapter_obj.cast<mindspore::PrimitivePyAdapterPtr>();
  mindspore::PrimitivePyPtr prim = prim_adapter->attached_primitive();
  if (prim == nullptr) {
    prim = std::make_shared<mindspore::PrimitivePy>(adapter_obj);
    prim_adapter->set_attached_primitive(prim);
  }
  auto eval_impl = mindspore::abstract::GetPrimitiveInferImpl(prim);
  if (eval_impl->Get().get() != nullptr) {
    return true;
  } else {
    return false;
  }
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

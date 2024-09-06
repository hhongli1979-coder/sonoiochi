//
// Created by jojo on 24-8-29.
//

#include "pybind_api/ir/ms_tensor_py.h"
#include "include/common/pybind_api/api_register.h"
#include "pybind_api/ir/tensor_py.h"
#include "runtime/pipeline/pipeline.h"

namespace mindspore {
namespace tensor {
struct PyObjDeleter {
  void operator()(PyObject *object) const { Py_DECREF(object); }
};
using PyObjectPtr = std::unique_ptr<PyObject, PyObjDeleter>;
PyObjectPtr SafePtr(PyObject *object) { return PyObjectPtr(object); }

// Representation of a custom Python type.
template <typename T>
struct PyType {
  PyObject_HEAD;
  T value;
};

PyObject* NewPythonObject(
    PyTypeObject* type,
    const TensorPtr &tensor);

PyObject* NewPythonObject(
    PyTypeObject* type,
    MsTensor &&tensor);

MsTensorPy MsTensorPy::MakeTensor(const py::array &input, const TypePtr &type_ptr) {
  py::gil_scoped_acquire acquire;
  // Get input buffer info.
  py::buffer_info buf = TensorPy::GetPyBufferFromPyArray(input);
  // Check data types.
  auto data_type = type_ptr ? type_ptr->type_id() : TypeId::kTypeUnknown;
  auto buf_type = TensorPy::GetDataType(buf);
  if (buf_type == TypeId::kTypeUnknown && data_type == TypeId::kTypeUnknown) {
    MS_LOG(EXCEPTION) << "Unsupported tensor type!";
  }
  MS_LOG(DEBUG) << "data_type: " << data_type << ", buf_type: " << buf_type;
  if (data_type == TypeId::kObjectTypeString || buf_type == TypeId::kObjectTypeString) {
    return MsTensorPy(TensorPy::MakeTensorOfNumpy(input));
  }
  // Use buf type as data type if type_ptr not set.
  if (data_type == TypeId::kTypeUnknown) {
    data_type = buf_type;
  }
  // Convert input array to C contiguous if need.
  std::unique_ptr<char[]> tmp_buf;
  if (!TensorPy::IsCContiguous(input)) {
    Py_buffer pybuf;
    if (PyObject_GetBuffer(input.ptr(), &pybuf, PyBUF_ANY_CONTIGUOUS) != 0) {
      MS_LOG(EXCEPTION) << "Failed to get buffer from the input!";
    }
    tmp_buf = std::make_unique<char[]>(pybuf.len);
    if (PyBuffer_ToContiguous(tmp_buf.get(), &pybuf, pybuf.len, 'C') != 0) {
      MS_LOG(EXCEPTION) << "Can't copy numpy.ndarray to a contiguous buffer.";
    }
    PyBuffer_Release(&pybuf);
    buf.ptr = tmp_buf.get();
  }
  // Get tensor shape.
  ShapeVector shape(buf.shape.begin(), buf.shape.end());
  if (data_type == buf_type) {
    // Use memory copy if input data type is the same as the required type.
    return MsTensorPy(std::make_shared<Tensor>(data_type, shape, buf.ptr, buf.size * buf.itemsize));
  }
  // Create tensor with data type converted.
  return MsTensorPy(std::make_shared<Tensor>(data_type, shape, buf.ptr, buf_type));
}

py::str MsTensorPy::ToString() {
  runtime::Pipeline::Get().WaitAll();
  if (c_tensor_->impl()->isa<tensor::Tensor>()) {
    return py::str(TensorPy::SyncAsNumpy(*c_tensor_->impl()->cast<tensor::TensorPtr>()));
  }
  return py::str(TensorPy::SyncAsNumpy(Tensor(*c_tensor_->impl())));
}

py::object MsTensorPy::MakePythonTensor(MsTensor &&ms_tensor) {
  auto m = py::module::import("mindspore.common");
  py::object py_tensor_class = m.attr("MsTensorPy");
  auto ms_tensor_py = py_tensor_class();
  auto obj_ptr = ms_tensor_py.cast<MsTensorPy *>();
  MS_EXCEPTION_IF_NULL(obj_ptr);
  obj_ptr->c_tensor_ = std::make_unique<MsTensor>(std::move(ms_tensor));
  return ms_tensor_py;
}

PyObject *MakePythonTensorWithCPython(MsTensor &&ms_tensor) {
  auto tensor_module = PyImport_ImportModule("mindspore.common.ms_tensor");
  if (!tensor_module) {
    MS_LOG(ERROR) << "Not found module";
    return nullptr;
  }

  auto py_type = PyObject_GetAttrString(tensor_module, "MsTensorPy");
  if (!py_type) {
    MS_LOG(ERROR) << "Not found type";
    return nullptr;
  }
  return NewPythonObject((PyTypeObject*)py_type, std::move(ms_tensor));
}

///////////////////////////////////////
///// Auto Generate py functions //////
///////////////////////////////////////

PyObject *MsTensorPy::add(const MsTensorPy &other) {
  MS_EXCEPTION_IF_NULL(c_tensor_);
  return MakePythonTensorWithCPython(c_tensor_->add(*other.c_tensor_));
}

PyObject *Tensor_add(PyObject* self_, PyObject* args, PyObject* kwargs) {
  // TODO: Call ADD
//  MsTensor &self = *(reinterpret_cast<MsTensorPy*>(self_)->c_tensor_);
//  if (!PyTuple_Check(args)) {
//    MS_LOG(ERROR) << "Not tuple";
//    return nullptr;
//  }
//
//  PyObject *arg = PyTuple_GetItem(args, 0);
//  const MsTensor &other = *(reinterpret_cast<MsTensorPy*>(arg)->c_tensor_);
  MsTensor out = MsTensor(std::make_shared<BaseTensor>());
  return MakePythonTensorWithCPython(std::move(out));
}

void RegMsTensorPy(const py::module *m) {
  // Define python MsTensorPy class.
  (void) py::class_<MsTensorPy>
      (*m, "MsTensor")
      .def(py::init([](const py::list &input, const TypePtr &type_ptr) {
             return MsTensorPy::MakeTensor(py::array(input), type_ptr);
           }),
           py::arg("input"), py::arg("dtype") = nullptr)
      .def(py::init([]() { return MsTensorPy(); }))
      .def("__str__", &MsTensorPy::ToString, R"mydelimiter(
                             Convert tensor to numpy.ndarray.

                             Returns:
                                 numpy.ndarray.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> array = data.asnumpy()
                                 >>> array
                                 array([[1., 1., 1.],
                                        [1., 1., 1.]])
                             )mydelimiter")
      .def("add", &MsTensorPy::add, py::return_value_policy::move)
      .def("__add__", &MsTensorPy::add, py::return_value_policy::move);
}

PyObject* MsTensor_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  if (!PyTuple_Check(args)) {
    MS_LOG(ERROR) << "Not tuple";
    return nullptr;
  }

  PyObject *arg = PyTuple_GetItem(args, 0);

  std::vector<long int> input;
  if (!PyList_Check(arg)) {
    PyObject *repr = PyObject_Repr(arg);
    if (repr == nullptr) {
      PyErr_Print();
      return nullptr;
    }
    MS_LOG(ERROR) << "not list, got " << PyUnicode_AsUTF8(repr);
    return nullptr;
  }
  Py_ssize_t size = PyList_Size(arg);
  for (Py_ssize_t i = 0; i < size; ++i) {
    PyObject *item = PyList_GetItem(arg, i);
    if (item && PyLong_Check(item)) {
      long int value = PyLong_AsLong(item);
      if (value == -1 && PyErr_Occurred()) {
        PyErr_Print();
      } else {
        input.push_back(value);
      }
    } else {
      MS_LOG(ERROR) << "Not long!";
      return nullptr;
    }
  }

  auto t = std::make_shared<Tensor>(input);
  return NewPythonObject(type, t);
}

PyObject* NewPythonObject(
    PyTypeObject* type,
    const TensorPtr &tensor) {
  PyObject* obj = type->tp_alloc(type, 0);
  if (obj) {
    auto v = (MsTensorPy *) obj;
    new (&v->c_tensor_) std::unique_ptr<MsTensor>();
    v->c_tensor_ = std::make_unique<MsTensor>(tensor);
  }
  return obj;
}

PyObject* NewPythonObject(
    PyTypeObject* type,
    MsTensor &&tensor) {
  PyObject* obj = type->tp_alloc(type, 0);
  if (obj) {
    auto v = (MsTensorPy *) obj;
    new (&v->c_tensor_) std::unique_ptr<MsTensor>();
    v->c_tensor_ = std::make_unique<MsTensor>(std::move(tensor));
  }
  return obj;
}

void RegTensorByCPython(py::module *m) {
  PyHeapTypeObject *heap_type = reinterpret_cast<PyHeapTypeObject *>(PyType_Type.tp_alloc(&PyType_Type, 0));
  if (!heap_type) {
    MS_LOG(ERROR) << "heap_type is null";
    return;
  }

  static std::vector<PyMethodDef> methods = {{"__add__", (PyCFunction)&Tensor_add, METH_VARARGS, "tensor add"},};

  static const char *type_name = "MsTensor";
  PyObjectPtr name  = SafePtr(PyUnicode_FromString(type_name));
  PyObjectPtr qualname = SafePtr(PyUnicode_FromString(type_name));

  heap_type->ht_name = name.release();
  heap_type->ht_qualname = qualname.release();
  PyTypeObject *py_type = &heap_type->ht_type;
  py_type->tp_name = type_name;
  py_type->tp_basicsize = sizeof(PyType<MsTensorPy>);
  py_type->tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HEAPTYPE;
  py_type->tp_new = MsTensor_pynew;
  py_type->tp_doc = PyDoc_STR("MsTensor objects!!!");
  py_type->tp_methods = methods.data();
  if (PyType_Ready(py_type) < 0) {
    MS_LOG(ERROR) << "py_type ready < 0";
    return;
  }
  m->add_object("MsTensor", reinterpret_cast<PyObject *>(py_type));
}
}
}

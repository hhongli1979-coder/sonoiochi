//
// Created by jojo on 24-8-29.
//

#include "pybind_api/ir/ms_tensor_py.h"
#include "include/common/pybind_api/api_register.h"
#include "pybind_api/ir/tensor_py.h"
#include "runtime/pipeline/pipeline.h"

namespace mindspore {
namespace tensor {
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
  PyObject *obj = ms_tensor_py.ptr();
  auto ms_tensor_obj = (MsTensorPy *) obj;
  MS_EXCEPTION_IF_NULL(ms_tensor_obj);
  ms_tensor_obj->c_tensor_ = std::make_unique<MsTensor>(std::move(ms_tensor));
  return ms_tensor_py;
}

///////////////////////////////////////
///// Auto Generate py functions //////
///////////////////////////////////////

py::object MsTensorPy::add(const MsTensorPy &other) {
  MS_EXCEPTION_IF_NULL(c_tensor_);
  return MakePythonTensor(c_tensor_->add(*other.c_tensor_));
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
}
}

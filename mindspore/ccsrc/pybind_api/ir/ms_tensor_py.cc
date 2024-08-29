//
// Created by jojo on 24-8-29.
//

#include "pybind_api/ir/ms_tensor_py.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
namespace tensor {
MsTensorPy::MsTensorPy() {
  c_tensor_ = std::make_unique<MsTensor>(std::make_shared<BaseTensor>());
}

py::object MsTensorPy::add(const MsTensorPy &other) {
  MS_EXCEPTION_IF_NULL(c_tensor_);
  return py::cast(MsTensorPy(c_tensor_->add(*other.c_tensor_)));
}

void RegMsTensorPy(const py::module *m) {
  // Define python MsTensorPy class.
  (void) py::class_<MsTensorPy>
  (*m, "MsTensor")
      .def(py::init<>([](){return MsTensorPy();}))
      .def("add", &MsTensorPy::add, py::return_value_policy::move);
}
}
}

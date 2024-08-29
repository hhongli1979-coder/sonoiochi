//
// Created by jojo on 24-8-29.
//

#include "pybind_api/ir/ms_tensor_py.h"
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
namespace tensor {
void RegMsTensorPy(const py::module *m) {
  // Define python MetaTensor class.
  (void) py::class_<MsTensorPy, std::shared_ptr<MsTensorPy>>
  (*m, "MsTensor")
      .def(py::init<>());
}
}
}

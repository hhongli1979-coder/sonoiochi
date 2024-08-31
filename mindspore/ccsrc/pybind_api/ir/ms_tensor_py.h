//
// Created by jojo on 24-8-29.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_MS_TENSOR_PY_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_MS_TENSOR_PY_H_

#include <memory>
#include <string>
#include <vector>

#include "pybind11/numpy.h"

#include "mindspore/core/include/ir/refactor/ms_tensor.h"
#include "include/common/np_dtype/np_dtypes.h"

namespace py = pybind11;

namespace mindspore {
namespace tensor {
class MsTensorPy final {
 public:
  MsTensorPy() = default;
  explicit MsTensorPy(BaseTensorPtr tensor) : c_tensor_(std::make_unique<MsTensor>(std::move(tensor))) {}
  explicit MsTensorPy(MsTensor &&ms_tensor) : c_tensor_(std::make_unique<MsTensor>(std::move(ms_tensor))) {}

  // New MsTensorPy and init c_tensor_;
  static MsTensorPy MakeTensor(const py::array &input, const TypePtr &type_ptr = nullptr);

  static py::object MakePythonTensor(MsTensor &&ms_tensor);

  py::str ToString();

  py::object add(const MsTensorPy &other);

 private:
  std::unique_ptr<MsTensor> c_tensor_;
};
}
}


#endif //MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_MS_TENSOR_PY_H_

//
// Created by jojo on 24-8-29.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_MS_TENSOR_PY_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_MS_TENSOR_PY_H_

#include <memory>
#include <string>
#include <vector>

#include "pybind11/numpy.h"

#include "ir/tensor.h"
#include "include/common/np_dtype/np_dtypes.h"

namespace py = pybind11;

namespace mindspore {
namespace tensor {
class MsTensorPy {
 public:
  MsTensorPy() = default;
};
}
}


#endif //MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_MS_TENSOR_PY_H_

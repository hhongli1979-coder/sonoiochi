//
// Created by jojo on 24-8-28.
//

#ifndef MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MSTENSOR_H_
#define MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MSTENSOR_H_

#include "include/ir/base_tensor.h"
#include "include/mindapi/base/macros.h"
#include "include/ir/refactor/operators.h"

namespace mindspore {
namespace tensor {
class MS_CORE_API MsTensor {
 public:
  MsTensor(std::unique_ptr<BaseTensor> impl) : impl_(std::move(impl)) {}

  // TODO: Auto generate Tensor function.
  // For example sin.
  MsTensor add(const MsTensor &other);

 private:
  std::unique_ptr<BaseTensor> impl_;
};

inline MsTensor MsTensor::add(const MsTensor &other) {
  return ops::add_Tensor::add(const_cast<MsTensor&>(*this), other);
}
}
}
#endif //MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MSTENSOR_H_

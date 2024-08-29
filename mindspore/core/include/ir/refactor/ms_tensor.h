//
// Created by jojo on 24-8-28.
//

#ifndef MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MSTENSOR_H_
#define MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MSTENSOR_H_

#include "mindspore/core/include/ir/base_tensor.h"
#include "mindspore/core/include/mindapi/base/macros.h"
#include "mindspore/core/include/ir/refactor/operators.h"

namespace mindspore {
namespace tensor {
class MS_CORE_API MsTensor {
 public:
  MsTensor(BaseTensorPtr impl) : impl_(std::move(impl)) {}

  MsTensor(MsTensor &&ms_tensor) : impl_(std::move(ms_tensor.impl_)) {}

  const ShapeVector &shape() const { return impl_->shape(); }

  TypeId data_type() const { return impl_->data_type(); }

  const BaseTensorPtr &impl() const { return impl_; }

  // TODO: Auto generate Tensor function.
  // For example sin.
  MsTensor add(const MsTensor &other);

 private:
  std::shared_ptr<BaseTensor> impl_;
};

inline MsTensor MsTensor::add(const MsTensor &other) {
  return ops::add_Tensor::add(const_cast<MsTensor&>(*this), other);
}
}
}
#endif //MINDSPORE_MINDSPORE_CORE_INCLUDE_IR_REFACTOR_MSTENSOR_H_

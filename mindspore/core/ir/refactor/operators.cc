//
// Created by jojo on 24-8-28.
//

#include "include/ir/refactor/operators.h"
#include "include/ir/refactor/op_reg.h"

namespace mindspore {
namespace ops {
tensor::MsTensor add_Tensor::add(const tensor::MsTensor &self, const tensor::MsTensor &other) {
  return AddOp::GetCallFun(AddOp::GetDispatchKey())(self, other);
}
}
}

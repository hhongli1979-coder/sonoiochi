//
// Created by jojo on 24-8-28.
//

#include "mindspore/core/include/ir/refactor/operators.h"
#include "mindspore/core/include/ir/refactor/op_reg.h"

namespace mindspore {
namespace ops {
tensor::MsTensor add_Tensor::add(const tensor::MsTensor &self, const tensor::MsTensor &other) {
  MS_LOG(DEBUG) << "call mindspore::ops::add_Tensor::add";
  return {std::make_shared<tensor::BaseTensor>()};
  // TODO: register ascend kernel.
  // return AddOp::GetCallFun(AddOp::GetDispatchKey())(self, other);
}
}
}

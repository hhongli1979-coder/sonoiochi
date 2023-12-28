//
// Created by jojo on 12/28/23.
//

#ifndef MINDSPORE_MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_SOFTMAX_EXT_H_
#define MINDSPORE_MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_SOFTMAX_EXT_H_

#include <vector>
#include <set>
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore {
namespace ops {
class MIND_API SoftmaxExtFuncImpl : public OpFuncImpl {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_SOFTMAX_EXT_H_

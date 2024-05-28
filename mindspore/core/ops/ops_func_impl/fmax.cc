#include "ops/ops_func_impl/fmax.h"
#include <memory>
#include <set>
#include <string>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "ops/op_utils.h"


namespace mindspore {
namespace ops {
BaseShapePtr FmaxFuncImpl::InferShape(const PrimitivePtr &primitive, 
                                      const std::vector<AbstractBasePtr> &input_args) const{
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  return BroadCastInferShape(prim_name, input_args);
}

TypePtr FmaxFuncImpl::InferType(const PrimitivePtr &primitive, 
                  const std::vector<AbstractBasePtr> &input_args) const{
  auto op_name = primitive->name();
  auto x_type = input_args[0]->GetType();
  return x_type -> Clone();
}
}  // namespace ops
}  // namespace mindspore
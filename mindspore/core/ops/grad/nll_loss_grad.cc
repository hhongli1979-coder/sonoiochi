#include "ops/grad/nll_loss_grad.h"

#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto x_shape_ptr = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  auto target_shape_ptr = input_args[kInputIndex2]->BuildShape()->cast<abstract::ShapePtr>();
  auto weight_shape_ptr = input_args[kInputIndex3]->BuildShape()->cast<abstract::ShapePtr>();
  auto x_shape = x_shape_ptr->shape();
  auto target_shape = target_shape_ptr->shape();
  auto weight_shape = weight_shape_ptr->shape();
  (void)CheckAndConvertUtils::CheckInRange("x_shape", SizeToLong(x_shape.size()), kIncludeBoth, {1.0, 2.0}, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("target_shape", SizeToLong(target_shape.size()), kEqual, 1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("weight_shape", SizeToLong(weight_shape.size()), kEqual, 1, prim_name);

  if (x_shape_ptr->IsDynamic() || weight_shape_ptr->IsDynamic() || target_shape_ptr->IsDynamic()) {
    return std::make_shared<abstract::Shape>(x_shape);
  }

  (void)CheckAndConvertUtils::Check("input_shape[0]", x_shape[kInputIndex0], kEqual, "target_shape",
                                    target_shape[kInputIndex0], prim_name, ValueError);
  if (x_shape.size() == 1)
    (void)CheckAndConvertUtils::Check("input_shape[0]", x_shape[kInputIndex0], kEqual, "weight_shape",
                                      weight_shape[kInputIndex0], prim_name, ValueError);
  else
    (void)CheckAndConvertUtils::Check("input_shape[1]", x_shape[kInputIndex1], kEqual, "weight_shape",
                                      weight_shape[kInputIndex0], prim_name, ValueError);

  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();

  auto target_type = input_args[kInputIndex2]->BuildType();
  std::set<TypePtr> target_check_list = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("target_type", target_type, target_check_list, prim_name);

  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto x_type = input_args[kInputIndex0]->BuildType();
  auto y_grad_type = input_args[kInputIndex1]->BuildType();
  auto weight_type = input_args[kInputIndex3]->BuildType();
  auto total_weight_type = input_args[kInputIndex4]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x_type", x_type, valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("y_grad_type", y_grad_type, valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("weight_type", weight_type, valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("total_weight_type", total_weight_type, valid_types, prim->name());

  std::map<std::string, TypePtr> types;
  (void)types.emplace("weight_type", weight_type);
  (void)types.emplace("total_weight_type", total_weight_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());

  return CheckAndConvertUtils::CheckTensorTypeValid("x_type", input_args[0]->BuildType(), valid_types, prim_name);
}
}  // namespace

AbstractBasePtr NLLLossGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 5;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                    InferShape(primitive, input_args)->shape());
}
REGISTER_PRIMITIVE_EVAL_IMPL(NLLLossGrad, prim::kPrimNLLLossGrad, NLLLossGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

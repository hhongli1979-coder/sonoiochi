#include <map>
#include <set>
#include <string>

#include "ops/nextafter.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"


namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr NextAfterInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  return BroadCastInferShape(prim_name, input_args);
}

TypePtr NextAfterInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x1", input_args[0]->BuildType());
  (void)types.emplace("x2", input_args[1]->BuildType());
  auto x1_infer_type = input_args[0]->BuildType();
  auto x2_infer_type = input_args[1]->BuildType();
  const std::set<TypePtr> input_valid_types = {kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x1", x1_infer_type, input_valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x2", x2_infer_type, input_valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, input_valid_types, prim->name());
  return x1_infer_type;
}
}  // namespace

AbstractBasePtr NextAfterInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = NextAfterInferType(primitive, input_args);
  auto infer_shape = NextAfterInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(NextAfter, prim::kPrimNextAfter, NextAfterInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

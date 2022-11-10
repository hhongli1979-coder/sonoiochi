#include "ops/multinomial_with_replacement.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

#include <set>

namespace mindspore {
namespace ops {

namespace {

abstract::ShapePtr MultinomialWithReplacementInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  const int64_t x_rank_max = 2;
  const int64_t x_rank_min = 1;
  if (x_shape.size() > x_rank_max || x_shape.size() < x_rank_min) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', input[x] dimension must be 1 or 2 in GPU, but got rank " << x_shape.size()
                             << ".";
  }
  auto num_samples_value = primitive->GetAttr("num_samples");
  MS_EXCEPTION_IF_NULL(num_samples_value);
  int64_t num_samples = GetValue<int64_t>(num_samples_value);
  if (num_samples < 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', num_samples"
                             << " should be a nonnegative number, but got " << num_samples << ".";
  }
  std::vector<int64_t> output_shape;
  if (x_shape.size() == x_rank_max) {
    output_shape.push_back(x_shape[0]);
  }
  output_shape.push_back(num_samples);
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr MultinomialWithReplacementInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 1, prim_name);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_type = input_args[0]->BuildType();
  const std::set x_valid_types = {kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, x_valid_types, prim_name);
  
  return std::make_shared<TensorType>(kInt64);
}
}  // namespace

AbstractBasePtr MultinomialWithReplacementInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  
  MS_EXCEPTION_IF_NULL(primitive);

  const int64_t kInputsNum = 1;

  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputsNum, primitive->name());
  auto infer_type = MultinomialWithReplacementInferType(primitive, input_args);
  auto infer_shape = MultinomialWithReplacementInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

int64_t MultinomialWithReplacement::get_num_samples() const {
  auto value_ptr = GetAttr("num_samples");
  return GetValue<int64_t>(value_ptr);
}

int MultinomialWithReplacement::get_seed() const {
  auto value_ptr = GetAttr("seed");
  return GetValue<int64_t>(value_ptr);
}

MIND_API_OPERATOR_IMPL(MultinomialWithReplacement, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(MultinomialWithReplacement, prim::kPrimMultinomialWithReplacement, MultinomialWithReplacementInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
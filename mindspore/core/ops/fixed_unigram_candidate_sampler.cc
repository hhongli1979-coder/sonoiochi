/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <set>
#include "ops/fixed_unigram_candidate_sampler.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr FixedUnigramCandidateSamplerInferShape(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  const constexpr int64_t kIndex0 = 0;
  const constexpr int64_t kIndex1 = 1;
  const constexpr int64_t kSize2 = 2;
  auto true_classes_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto true_classes_dim = SizeToLong(true_classes_shape.size());
  (void)CheckAndConvertUtils::CheckInteger("true_classes dimension", true_classes_dim, kEqual, kSize2, prim_name);
  auto num_sampled = GetValue<int64_t>(primitive->GetAttr("num_sampled"));
  auto num_true = GetValue<int64_t>(primitive->GetAttr("num_true"));
  if (num_true != true_classes_shape[kIndex1]) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', 'num_true' must equal to the second dimension length of "
                             << "the input tensor 'true_classes', got [" << num_true << "] and ["
                             << true_classes_shape[kIndex1] << "].";
  }

  auto output_shape = true_classes_shape;
  output_shape.erase(output_shape.begin());
  output_shape[kIndex0] = num_sampled;
  abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(output_shape);
  abstract::ShapePtr in_shape = std::make_shared<abstract::Shape>(true_classes_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{out_shape, in_shape, out_shape});
}

TuplePtr FixedUnigramCandidateSamplerInferType(const PrimitivePtr &prim,
                                               const std::vector<AbstractBasePtr> &input_args) {
  auto name = prim->name();
  const std::set<TypePtr> type = {kInt64};
  auto valid_type =
    CheckAndConvertUtils::CheckTypeValid("true_classes", input_args[kInputIndex0]->BuildType(), type, name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{valid_type, kFloat32, kFloat32});
}
}  // namespace

MIND_API_BASE_IMPL(FixedUnigramCandidateSampler, PrimitiveC, BaseOperator);
AbstractBasePtr FixedUnigramCandidateSamplerInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = FixedUnigramCandidateSamplerInferType(primitive, input_args);
  auto infer_shape = FixedUnigramCandidateSamplerInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(FixedUnigramCandidateSampler, prim::kPrimFixedUnigramCandidateSampler,
                             FixedUnigramCandidateSamplerInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

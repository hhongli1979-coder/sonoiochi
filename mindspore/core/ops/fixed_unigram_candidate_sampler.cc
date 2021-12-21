/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "ops/fixed_unigram_candidate_sampler.h"
#include <set>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto num_sampled = GetValue<int64_t>(primitive->GetAttr("num_sampled"));
  auto output_shape = input_shape;
  output_shape.erase(output_shape.begin());
  output_shape[0] = num_sampled;
  abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(output_shape);
  abstract::ShapePtr in_shape = std::make_shared<abstract::Shape>(input_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{out_shape, in_shape, out_shape});
}

TuplePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  MS_EXCEPTION_IF_NULL(prim);
  auto name = prim->name();
  const std::set<TypePtr> type = {kInt64};
  auto valid_type = CheckAndConvertUtils::CheckTypeValid("true_classes", input_args[0]->BuildType(), type, name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{valid_type, kFloat32, kFloat32});
}
}  // namespace

AbstractBasePtr FixedUnigramCandidateSamplerInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infertypes = InferType(primitive, input_args);
  auto infershapes = InferShape(primitive, input_args);
  return abstract::MakeAbstract(infershapes, infertypes);
}

REGISTER_PRIMITIVE_EVAL_IMPL(FixedUnigramCandidateSampler, prim::kPrimFixedUnigramCandidateSampler,
                             FixedUnigramCandidateSamplerInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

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

#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "ops/grad/embedding_bag_per_sample_weights_grad.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr EmbeddingBagPerSampleWeightsGradInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto output_shape = indices_shape;
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr EmbeddingBagPerSampleWeightsGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex3]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex4]);

  auto op_name = prim->name();

  const std::set<TypePtr> weight_valid_types = {kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("grad", input_args[kInputIndex0]->BuildType(), weight_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("weight", input_args[kInputIndex4]->BuildType(), weight_valid_types, op_name);
  const std::set<TypePtr> indices_valid_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", input_args[kInputIndex1]->BuildType(), indices_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("offset", input_args[kInputIndex2]->BuildType(), indices_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("offset2bag", input_args[kInputIndex3]->BuildType(), indices_valid_types, op_name);

  auto grad_type = input_args[kInputIndex0]->BuildType();
  return grad_type;
}
}  // namespace

AbstractBasePtr EmbeddingBagPerSampleWeightsGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 5;
  //检验输入个数
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = EmbeddingBagPerSampleWeightsGradInferType(primitive, input_args);
  auto infer_shape = EmbeddingBagPerSampleWeightsGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
MIND_API_OPERATOR_IMPL(EmbeddingBagPerSampleWeightsGrad, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(EmbeddingBagPerSampleWeightsGrad, prim::kPrimEmbeddingBagPerSampleWeightsGrad, EmbeddingBagPerSampleWeightsGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

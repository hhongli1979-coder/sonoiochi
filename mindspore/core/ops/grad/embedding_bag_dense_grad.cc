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
#include "ops/grad/embedding_bag_dense_grad.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr EmbeddingBagDenseGradInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto output_shape = grad_shape;
  auto num_weight = GetValue<int64_t>(primitive->GetAttr("num_weights"));
  output_shape[0] = num_weight;
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr EmbeddingBagDenseGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex3]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex4]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex5]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex6]);

  auto op_name = prim->name();

  const std::set<TypePtr> grad_valid_types = {kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("grad", input_args[kInputIndex0]->BuildType(), grad_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("per_sample_weights", input_args[kInputIndex4]->BuildType(), grad_valid_types, op_name);
  const std::set<TypePtr> indices_valid_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", input_args[kInputIndex1]->BuildType(), indices_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("offset", input_args[kInputIndex2]->BuildType(), indices_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("offset2bag", input_args[kInputIndex3]->BuildType(), indices_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("bag_size", input_args[kInputIndex5]->BuildType(), indices_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("maximum_indices", input_args[kInputIndex6]->BuildType(), indices_valid_types, op_name);
  
  auto grad_type = input_args[kInputIndex0]->BuildType();
  return grad_type;
}
}  // namespace

AbstractBasePtr EmbeddingBagDenseGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 7;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = EmbeddingBagDenseGradInferType(primitive, input_args);
  auto infer_shape = EmbeddingBagDenseGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
MIND_API_OPERATOR_IMPL(EmbeddingBagDenseGrad, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(EmbeddingBagDenseGrad, prim::kPrimEmbeddingBagDenseGrad, EmbeddingBagDenseGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

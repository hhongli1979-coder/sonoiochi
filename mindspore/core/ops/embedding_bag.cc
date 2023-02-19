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
#include "ops/embedding_bag.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr EmbeddingBagInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto weight_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto weight_size = SizeToLong(weight_shape.size());
  const int64_t dim = 2;
  (void)CheckAndConvertUtils::CheckInteger("input_weight_size", weight_size, kEqual, dim, prim_name);

  auto output_shape = weight_shape;

  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto indices_size = SizeToLong(indices_shape.size());

  auto offsets_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto offsets_size = SizeToLong(offsets_shape.size());
  int64_t offsets_lens = offsets_shape[0];

  auto psw_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  if (indices_shape != psw_shape) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name
                             << "', the input indices and per_sample_weights should be the same shape.";
  }

  auto include_last_offset = GetValue<bool>(primitive->GetAttr("include_last_offset"));

  if (indices_size == 2) {
    if (include_last_offset) {
      output_shape[0] = indices_shape[0] - 1;
    } else {
      output_shape[0] = indices_shape[0];
    }
  } else if (indices_size == 1) {
    if (offsets_size != 1) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', when input indices is 1D, the offsets should be 1D, but got " << offsets_size << ".";
    }
    if (include_last_offset) {
      output_shape[0] = offsets_lens - 1;
    } else {
      output_shape[0] = offsets_lens;
    }
  } else {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the input indices size must be equal to 2 or 1, but got " << indices_size << ".";
  }

  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr EmbeddingBagInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex3]);

  auto op_name = prim->name();

  const std::set<TypePtr> weight_valid_types = {kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("weight", input_args[kInputIndex0]->BuildType(), weight_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("per_sample_weights", input_args[kInputIndex3]->BuildType(), weight_valid_types, op_name);
  const std::set<TypePtr> indices_valid_types = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", input_args[kInputIndex1]->BuildType(), indices_valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("offsets", input_args[kInputIndex2]->BuildType(), indices_valid_types, op_name);

  auto weight_type = input_args[kInputIndex0]->BuildType();
  return weight_type;
}
}  // namespace

AbstractBasePtr EmbeddingBagInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = EmbeddingBagInferType(primitive, input_args);
  auto infer_shape = EmbeddingBagInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
MIND_API_OPERATOR_IMPL(EmbeddingBag, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(EmbeddingBag, prim::kPrimEmbeddingBag, EmbeddingBagInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

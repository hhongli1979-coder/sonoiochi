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

#include "ops/nll_loss.h"

#include <algorithm>
#include <memory>
#include <set>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr NLLLossInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }

  auto x_shape_ptr = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  auto target_shape_ptr = input_args[kInputIndex1]->BuildShape()->cast<abstract::ShapePtr>();
  auto weight_shape_ptr = input_args[kInputIndex2]->BuildShape()->cast<abstract::ShapePtr>();
  auto x_shape = x_shape_ptr->shape();
  auto target_shape = target_shape_ptr->shape();
  auto weight_shape = weight_shape_ptr->shape();
  (void)CheckAndConvertUtils::CheckInRange("x rank", SizeToLong(x_shape.size()), kIncludeBoth, {1.0, 2.0}, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("target rank", SizeToLong(target_shape.size()), kEqual, 1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("weight rank", SizeToLong(weight_shape.size()), kEqual, 1, prim_name);

  if (x_shape_ptr->IsDynamic() || weight_shape_ptr->IsDynamic() || target_shape_ptr->IsDynamic()) {
    ShapeVector total_weight_shape_resize;
    auto total_weight_shape_resize_ptr = std::make_shared<abstract::Shape>(total_weight_shape_resize);
    return std::make_shared<abstract::TupleShape>(
      std::vector<abstract::BaseShapePtr>{target_shape_ptr, total_weight_shape_resize_ptr});
  }

  CheckAndConvertUtils::Check("input_shape[0]", x_shape[0], kEqual, "target_shape", target_shape[kInputIndex0],
                              prim_name, ValueError);
  if (x_shape.size() == 1) {
    CheckAndConvertUtils::Check("input_shape[0]", x_shape[0], kEqual, "weight_shape", weight_shape[kInputIndex0],
                                prim_name, ValueError);
  } else {
    CheckAndConvertUtils::Check("input_shape[1]", x_shape[1], kEqual, "weight_shape", weight_shape[kInputIndex0],
                                prim_name, ValueError);
  }

  ShapeVector target_shape_resize;
  ShapeVector total_weight_shape_resize;
  auto target_shape_resize_ptr = std::make_shared<abstract::Shape>(target_shape_resize);
  auto total_weight_shape_resize_ptr = std::make_shared<abstract::Shape>(total_weight_shape_resize);
  int64_t reduction;
  CheckAndConvertUtils::GetReductionEnumValue(primitive->GetAttr(kReduction), &reduction);
  if (reduction == NONE) {
    return std::make_shared<abstract::TupleShape>(
      std::vector<abstract::BaseShapePtr>{input_args[1]->BuildShape(), total_weight_shape_resize_ptr});
  }
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{target_shape_resize_ptr, total_weight_shape_resize_ptr});
}

TuplePtr NLLLossInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();

  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  const std::set<TypePtr> t_valid_types = {kInt32};
  auto x_type = input_args[kInputIndex0]->BuildType();
  auto target_type = input_args[kInputIndex1]->BuildType();
  auto weight_type = input_args[kInputIndex2]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x_type", x_type, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("t_type", target_type, t_valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("w_type", weight_type, valid_types, prim_name);

  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type, weight_type});
}
}  // namespace

AbstractBasePtr NLLLossInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputsNum = 3;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, kInputsNum,
                                           prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_shape = NLLLossInferShape(primitive, input_args);
  auto infer_type = NLLLossInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(NLLLoss, prim::kPrimNLLLoss, NLLLossInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

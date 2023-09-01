/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/ctcloss_v2.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
abstract::TupleShapePtr CTCLossV2FuncImpl::InferShape(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  constexpr size_t kLenLogProbs = 3;
  constexpr size_t kLenTarget = 2;
  constexpr int64_t kMulti = 2;
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  ShapeVector log_probs_shape = input_args[kIndex0]->BuildShape()->GetShapeVector();
  ShapeVector targets_shape = input_args[kIndex1]->BuildShape()->GetShapeVector();
  ShapeVector input_lengths_shape;
  ShapeVector target_lengths_shape;

  if (input_args[kIndex2]->isa<abstract::AbstractTuple>()) {
    auto size = input_args[kIndex2]->cast<abstract::AbstractTuplePtr>()->elements().size();
    input_lengths_shape = std::make_shared<abstract::Shape>(std::vector<int64_t>{SizeToLong(size)})->shape();
  } else {
    input_lengths_shape = input_args[kIndex2]->BuildShape()->GetShapeVector();
  }
  if (input_args[kIndex3]->isa<abstract::AbstractTuple>()) {
    auto size = input_args[kIndex3]->cast<abstract::AbstractTuplePtr>()->elements().size();
    target_lengths_shape = std::make_shared<abstract::Shape>(std::vector<int64_t>{SizeToLong(size)})->shape();
  } else {
    target_lengths_shape = input_args[kIndex3]->BuildShape()->GetShapeVector();
  }

  if (IsDynamicRank(log_probs_shape) || IsDynamicRank(targets_shape) || IsDynamicRank(input_lengths_shape) ||
      IsDynamicRank(target_lengths_shape)) {
    ShapeVector neg_log_dyn_shape{abstract::Shape::kShapeDimAny};
    ShapeVector log_alpha_dyn_shape{abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                                abstract::Shape::kShapeDimAny};
    auto neg_log_shape_ptr = std::make_shared<abstract::Shape>(std::move(neg_log_dyn_shape));
    auto log_alpha_shape_ptr = std::make_shared<abstract::Shape>(std::move(log_alpha_dyn_shape));
    return std::make_shared<abstract::TupleShape>(
      std::vector<abstract::BaseShapePtr>{neg_log_shape_ptr, log_alpha_shape_ptr});
  }

  (void)CheckAndConvertUtils::CheckValue("dim of log_probs", log_probs_shape.size(), kEqual, kLenLogProbs, prim_name);
  (void)CheckAndConvertUtils::CheckValue("dim of targets", targets_shape.size(), kEqual, kLenTarget, prim_name);

  int64_t T = log_probs_shape[kIndex0];
  int64_t N = log_probs_shape[kIndex1];
  int64_t C = log_probs_shape[kIndex2];
  int64_t S = targets_shape[kIndex1];

  int64_t padded_S = (S == abstract::Shape::kShapeDimAny) ? abstract::Shape::kShapeDimAny : (kMulti * S + 1);
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice) {
    padded_S = (padded_S + kAlignSize - 1) / kAlignSize * kAlignSize;
  }
  abstract::ShapePtr neg_log_shape = std::make_shared<abstract::Shape>(std::vector<int64_t>{N});
  abstract::ShapePtr log_alpha_shape = std::make_shared<abstract::Shape>(std::vector<int64_t>{N, T, padded_S});

  if (IsDynamicShape(log_probs_shape) || IsDynamicShape(targets_shape) || IsDynamicShape(input_lengths_shape) ||
      IsDynamicShape(target_lengths_shape)) {
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{neg_log_shape, log_alpha_shape});
  }

  (void)CheckAndConvertUtils::CheckValue<size_t>("dim of input_lengths", input_lengths_shape.size(), kEqual, kDim1,
                                                 prim_name);
  (void)CheckAndConvertUtils::CheckValue<size_t>("dim of target_lengths", target_lengths_shape.size(), kEqual, kDim1,
                                                 prim_name);
  (void)CheckAndConvertUtils::CheckValue<int64_t>("input_lengths[0]", input_lengths_shape[0], kEqual, N, prim_name);
  (void)CheckAndConvertUtils::CheckValue<int64_t>("target_lengths[0]", target_lengths_shape[0], kEqual, N, prim_name);

  // check blank
  auto blank = GetValue<int64_t>(input_args[4]->GetValue());
  CheckAndConvertUtils::CheckInRange(kAttrBlank, blank, kIncludeLeft, {0, C}, prim_name);

  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{neg_log_shape, log_alpha_shape});
}

TuplePtr CTCLossV2FuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto name = primitive->name();
  auto type = CheckAndConvertUtils::CheckTypeValid("log_probs", input_args[kInputIndex0]->GetType(),
                                                   {kFloat32, kFloat64}, name);
  (void)CheckAndConvertUtils::CheckTypeValid("targets", input_args[kInputIndex1]->GetType(), {kInt32, kInt64}, name);

  CheckInputLengthType("input_lengths", input_args[kInputIndex2], {kInt32, kInt64}, name);
  CheckInputLengthType("target_lengths", input_args[kInputIndex3], {kInt32, kInt64}, name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{type, type});
}
}  // namespace ops
}  // namespace mindspore

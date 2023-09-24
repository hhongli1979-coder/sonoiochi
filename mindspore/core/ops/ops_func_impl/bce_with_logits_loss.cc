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

#include "ops/ops_func_impl/bce_with_logits_loss.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
namespace {
std::pair<bool, std::vector<int64_t>> DynCheckShapeSame(const ShapeVector &x_shape, const ShapeVector &y_shape) {
  if (IsDynamicRank(x_shape)) {
    return std::make_pair(true, y_shape);
  }
  if (IsDynamicRank(y_shape)) {
    return std::make_pair(true, x_shape);
  }
  if (x_shape.size() != y_shape.size()) {
    return std::make_pair(false, std::vector<int64_t>{});
  }
  std::vector<int64_t> exact_shape(x_shape);
  for (size_t i = 0; i < y_shape.size(); ++i) {
    if (exact_shape[i] == y_shape[i]) {
      continue;
    }
    if (exact_shape[i] == abstract::TensorShape::kShapeDimAny) {
      exact_shape[i] = y_shape[i];
    } else if (y_shape[i] != abstract::TensorShape::kShapeDimAny) {
      return std::make_pair(false, std::vector<int64_t>{});
    }
  }
  return std::make_pair(true, exact_shape);
}
}  // namespace

BaseShapePtr BCEWithLogitsLossFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();

  auto logits_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  auto label_shape = input_args[kInputIndex1]->GetShape()->GetShapeVector();
  auto [check, exact_shape] = DynCheckShapeSame(logits_shape, label_shape);
  if (!check) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the two input 'logits' and 'label' shape are not equal.";
  }

  auto weight_shape = input_args[kInputIndex2]->GetShape()->GetShapeVector();
  auto pos_weight_shape = input_args[kInputIndex3]->GetShape()->GetShapeVector();
  auto broadcast_weight_shape = CalBroadCastShape(exact_shape, weight_shape, op_name, "logits", "weight");
  auto broadcast_pos_weight_shape = CalBroadCastShape(exact_shape, pos_weight_shape, op_name, "logits", "pos_weight");
  auto [check_out, out_shape] = DynCheckShapeSame(broadcast_weight_shape, broadcast_pos_weight_shape);
  if (!check_out) {
    MS_EXCEPTION(ValueError)
      << "For '" << op_name
      << "', the two input 'weight' and 'pos_weight' shape can not broadcast to logits and label.";
  }

  auto reduction_opt = GetScalarValue<int64_t>(input_args[kInputIndex4]->GetValue());
  if (!reduction_opt.has_value()) {
    return std::make_shared<abstract::TensorShape>(ShapeVector{abstract::TensorShape::kShapeRankAny});
  }

  auto reduction = reduction_opt.value();
  // For BCEWithLogitsLoss, if reduction in ('mean', 'sum'), output will be a scalar.
  if (reduction != 0) {
    return std::make_shared<abstract::TensorShape>(std::move(ShapeVector{}));
  }
  return std::make_shared<abstract::TensorShape>(std::move(out_shape));
}

TypePtr BCEWithLogitsLossFuncImpl::InferType(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  auto logits_type = input_args[kInputIndex0]->GetType();
  return logits_type->Clone();
}

int32_t BCEWithLogitsLossFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  auto reduction_opt = GetScalarValue<int64_t>(input_args[kInputIndex4]->GetValue());
  if (MS_UNLIKELY(!reduction_opt.has_value())) {
    return OP_CHECK_RETRY;
  }
  auto reduction = reduction_opt.value();
  if (MS_UNLIKELY(reduction < 0 || reduction > 2)) {
    MS_LOG(EXCEPTION) << "The `reduction` value " << reduction << " is invalid, " << primitive->name()
                      << " only support 'none', 'mean' and 'sum'.";
  }
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore

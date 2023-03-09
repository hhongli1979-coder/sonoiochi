/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "ops/fusion/pad_fusion.h"

#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "ops/base_operator.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(PadFusion, Pad);
void PadFusion::Init(const PaddingMode &padding_mode, const float constant_value) {
  this->set_padding_mode(padding_mode);
  this->set_constant_value(constant_value);
}

void PadFusion::set_padding_mode(const PaddingMode &padding_mode) {
  int64_t swi = padding_mode;
  (void)this->AddAttr(kPaddingMode, api::MakeValue(swi));
}

void PadFusion::set_constant_value(const float constant_value) {
  (void)this->AddAttr(kConstantValue, api::MakeValue(constant_value));
}

PaddingMode PadFusion::get_padding_mode() const {
  auto value_ptr = GetAttr(kPaddingMode);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return PaddingMode(GetValue<int64_t>(value_ptr));
}
float PadFusion::get_constant_value() const {
  auto value_ptr = GetAttr(kConstantValue);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<float>(value_ptr);
}

namespace {
constexpr size_t kPaddingsItemSize = 2;

void CheckPaddings(size_t x_rank, const std::vector<int64_t> &paddings) {
  if (paddings.size() != x_rank * kPaddingsItemSize) {
    MS_EXCEPTION(ValueError)
      << "For 'PadFusion', the length of 'paddings' must be equal to the rank of 'input_x', but got " << paddings.size()
      << " vs " << x_rank;
  }
  for (size_t i = 0; i < paddings.size(); ++i) {
    if (paddings[i] < 0) {
      MS_EXCEPTION(ValueError) << "For 'PadFusion', all elements of 'paddings' must be >= 0, but got paddings[" << i
                               << "] = " << paddings[i];
    }
  }
}

abstract::ShapePtr PadFusionInferShape(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim->name());

  ShapeVector out_shape;
  auto prim_name = prim->name();
  auto x_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, kInputIndex0);
  auto x_shape = x_shape_ptr->shape();
  // Rank of input x is unknown
  if (IsDynamicRank(x_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
  }
  // Rank of input x is known, but may has unknown dimension on some axes
  auto x_rank = x_shape.size();
  if (!input_args[kInputIndex1]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(ValueError) << "For 'PadFusion', the 2nd input padding must be tensor.";
  }
  (void)CheckAndConvertUtils::CheckTensorTypeValid("padding", input_args[kInputIndex1]->BuildType(), {kInt32},
                                                   prim_name);
  std::vector<int64_t> paddings =
    CheckAndConvertUtils::CheckTensorIntValue("padding", input_args[kInputIndex1]->BuildValue(), prim_name);
  CheckPaddings(x_rank, paddings);
  for (size_t i = 0; i < x_rank; ++i) {
    auto sh = x_shape[i];
    if (x_shape[i] >= 0) {
      sh += (paddings[kPaddingsItemSize * i] + paddings[kPaddingsItemSize * i + 1]);
    }
    out_shape.push_back(sh);
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr PadFusionInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[kInputIndex0]->BuildType(), {kTensorType},
                                             prim_name);
}
}  // namespace

class MIND_API PadFusionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return PadFusionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return PadFusionInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(PadFusion, prim::kPrimPadFusion, PadFusionInfer, false);
}  // namespace ops
}  // namespace mindspore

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

#include "ops/fusion/full_connection.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(FullConnection, BaseOperator);
void FullConnection::set_has_bias(const bool has_bias) { (void)this->AddAttr(kHasBias, api::MakeValue(has_bias)); }

bool FullConnection::get_has_bias() const {
  auto value_ptr = GetAttr(kHasBias);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<bool>(value_ptr);
}

void FullConnection::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, api::MakeValue(axis)); }
int64_t FullConnection::get_axis() const {
  auto value_ptr = GetAttr(kAxis);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<int64_t>(value_ptr);
}

void FullConnection::set_use_axis(const bool use_axis) { (void)this->AddAttr(kUseAxis, api::MakeValue(use_axis)); }
bool FullConnection::get_use_axis() const {
  auto value_ptr = GetAttr(kUseAxis);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<bool>(value_ptr);
}

void FullConnection::set_activation_type(const ActivationType &activation_type) {
  int64_t swi = activation_type;
  (void)this->AddAttr(kActivationType, api::MakeValue(swi));
}
ActivationType FullConnection::get_activation_type() const {
  auto value_ptr = GetAttr(kActivationType);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return ActivationType(GetValue<int64_t>(value_ptr));
}
void FullConnection::Init(const bool has_bias, const int64_t axis, const bool use_axis,
                          const ActivationType &activation_type) {
  this->set_has_bias(has_bias);
  this->set_axis(axis);
  this->set_use_axis(use_axis);
  this->set_activation_type(activation_type);
}

namespace {
int CheckFullConnectionAxisTensor(const std::vector<int64_t> &input_shape, const std::vector<int64_t> &weights_shape,
                                  const int64_t &axis, bool use_axis, int input_rank) {
  int new_k = 1;
  if (use_axis) {
    for (size_t i = (size_t)(axis); i < (size_t)input_rank; ++i) {
      new_k *= input_shape[i];
    }
    if (new_k != weights_shape[1]) {
      MS_EXCEPTION(TypeError) << "input tensor 'weight' is invalid ";
    }
  } else {
    new_k = weights_shape[1];
  }
  if (new_k == 0) {
    MS_EXCEPTION(ValueError) << "wrong input weights tensor.";
  }
  return new_k;
}

abstract::ShapePtr FullConnectionInferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto constexpr kMaxShapeSize = 8;
  auto constexpr kFullConnectionInputNum2 = 2;
  auto constexpr kFullConnectionInputNum3 = 3;
  auto prim_name = primitive->name();
  auto input_shape_ptr = input_args[kInputIndex0]->BuildShape();
  MS_EXCEPTION_IF_NULL(input_shape_ptr);
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_shape_ptr)[kShape];
  ValuePtr use_axis_ptr = primitive->GetAttr(kUseAxis);
  MS_EXCEPTION_IF_NULL(use_axis_ptr);
  bool use_axis = GetValue<bool>(use_axis_ptr);
  ValuePtr has_bias_ptr = primitive->GetAttr(kHasBias);
  MS_EXCEPTION_IF_NULL(has_bias_ptr);
  bool has_bias = GetValue<bool>(has_bias_ptr);
  ValuePtr axis_ptr = primitive->GetAttr(kAxis);
  MS_EXCEPTION_IF_NULL(axis_ptr);
  auto axis = GetValue<int64_t>(axis_ptr);
  if ((has_bias && input_args.size() != kFullConnectionInputNum3) ||
      (!has_bias && input_args.size() != kFullConnectionInputNum2)) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name
                             << "', the size of 'input' should match to bias set as 'has_bias' is " << has_bias;
  }
  auto input_rank = SizeToLong(input_shape.size());
  if (use_axis) {
    CheckAndConvertUtils::CheckInRange("axis", axis, kIncludeLeft, {-input_rank - 1, input_rank}, prim_name);
  }
  auto weights_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  if (IsDynamicRank(input_shape) || IsDynamicRank(weights_shape)) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }
  auto new_k = CheckFullConnectionAxisTensor(input_shape, weights_shape, axis, use_axis, input_rank);
  if (has_bias) {
    auto bias = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
    if (bias[0] != weights_shape[0]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "', the input bias shape uneque to weight shape, wrong input tensor.";
    }
  }
  (void)CheckAndConvertUtils::CheckInteger("input shape size", SizeToLong(input_shape.size()), kLessThan, kMaxShapeSize,
                                           prim_name);
  ShapeVector out_shape = {};
  if (use_axis) {
    (void)out_shape.insert(out_shape.end(), axis + 1, weights_shape[0]);
  } else {
    int total = 1;
    for (size_t i = 0; i < input_shape.size(); ++i) {
      total *= input_shape[i];
    }
    if (new_k != 0) {
      int batch_size = total / new_k;
      out_shape[0] = batch_size;
    }
    out_shape[1] = weights_shape[0];
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr FullConnectionInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[kInputIndex0]->BuildType(), {kTensorType},
                                             prim_name);
}
}  // namespace

class MIND_API FullConnectionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return FullConnectionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return FullConnectionInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(FullConnection, prim::kPrimFullConnection, FullConnectionInfer, false);
}  // namespace ops
}  // namespace mindspore

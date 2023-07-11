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
#include "mindapi/src/helper.h"
#include "ops/op_name.h"
#include "ops/nn_ops.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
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
int CheckFullConnectionAxisTensor(const std::vector<int64_t> &input0_shape, const std::vector<int64_t> &input1_shape,
                                  const int64_t &axis, bool use_axis, int input_rank) {
  int new_k = 1;
  if (use_axis) {
    for (size_t i = (size_t)(axis); i < (size_t)input_rank; ++i) {
      new_k *= input0_shape[i];
    }
    if (new_k != input1_shape[1]) {
      MS_EXCEPTION(ValueError) << "For ops FullConnection, the 2nd input tensor shape is invalid, input0_shape: "
                               << input1_shape << ", input1_shape: " << input1_shape;
    }
  } else {
    new_k = input1_shape[1];
  }
  return new_k;
}

abstract::ShapePtr FullConnectionInferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  ValuePtr has_bias_ptr = primitive->GetAttr(kHasBias);
  MS_EXCEPTION_IF_NULL(has_bias_ptr);
  bool has_bias = GetValue<bool>(has_bias_ptr);
  auto input_num = SizeToLong(input_args.size());
  if ((has_bias && input_num != kSize3) || (!has_bias && input_num != kSize2)) {
    MS_EXCEPTION(ValueError)
      << "For '" << prim_name
      << "', the size of 'input' should be 3 if 'has_bias' is true or be 2 if 'has_bias' is false";
  }
  ValuePtr use_axis_ptr = primitive->GetAttr(kUseAxis);
  MS_EXCEPTION_IF_NULL(use_axis_ptr);
  bool use_axis = GetValue<bool>(use_axis_ptr);
  ValuePtr axis_ptr = primitive->GetAttr(kAxis);
  MS_EXCEPTION_IF_NULL(axis_ptr);
  auto axis = GetValue<int64_t>(axis_ptr);

  auto input_shape_ptr = input_args[kInputIndex0]->BuildShape();
  MS_EXCEPTION_IF_NULL(input_shape_ptr);
  auto input0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_shape_ptr)[kShape];
  auto input_rank = SizeToLong(input0_shape.size());
  if (use_axis) {
    CheckAndConvertUtils::CheckInRange("axis", axis, kIncludeLeft, {-input_rank - 1, input_rank}, prim_name);
  }

  auto input1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  if (IsDynamicRank(input0_shape) || IsDynamicRank(input1_shape)) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }

  auto new_k = CheckFullConnectionAxisTensor(input0_shape, input1_shape, axis, use_axis, input_rank);
  if (has_bias) {
    auto bias_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
    if (bias_shape[0] != input1_shape[0]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "', the input bias shape unequel to weight shape, wrong input tensor.";
    }
  }

  ShapeVector out_shape = input0_shape;
  if (use_axis) {
    out_shape.resize(axis + 1);
    out_shape[axis] = input1_shape[0];
  } else {
    int total = 1;
    for (size_t i = 0; i < input0_shape.size(); ++i) {
      total *= input0_shape[i];
    }
    out_shape.resize(kSize2);
    (void)CheckAndConvertUtils::CheckInteger("new_k attr", IntToLong(new_k), kNotEqual, 0, prim_name);
    int batch_size = total / new_k;
    out_shape[0] = batch_size;
    out_shape[1] = input1_shape[0];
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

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

#include "ops/fusion/mat_mul_fusion.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "ops/base_operator.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/log_adapter.h"
#include "abstract/ops/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "ops/lite_ops.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(MatMulFusion, MatMul);
void MatMulFusion::Init(bool transpose_a, bool transpose_b, const ActivationType &activation_type) {
  set_transpose_a(transpose_a);
  set_transpose_b(transpose_b);
  set_activation_type(activation_type);
}

void MatMulFusion::set_activation_type(const ActivationType activation_type) {
  int64_t act = activation_type;
  (void)this->AddAttr(kActivationType, api::MakeValue(act));
}

ActivationType MatMulFusion::get_activation_type() const {
  auto value_ptr = GetAttr(kActivationType);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return ActivationType(GetValue<int64_t>(value_ptr));
}

namespace {
abstract::ShapePtr MatMulFusionInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  constexpr auto kMatMulInputNum = 2;
  const std::string op_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual,
                                           kMatMulInputNum, op_name);
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 0);

  MS_EXCEPTION_IF_NULL(x);
  MS_EXCEPTION_IF_NULL(x->shape());
  auto y = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 1);
  MS_EXCEPTION_IF_NULL(y);
  MS_EXCEPTION_IF_NULL(y->shape());
  auto x_shp = x->shape()->shape();
  auto y_shp = y->shape()->shape();
  auto dim_index = x_shp.size() - 1;

  ValuePtr transpose_a_ptr = primitive->GetAttr("transpose_a");
  ValuePtr transpose_b_ptr = primitive->GetAttr("transpose_b");
  bool transpose_a = GetValue<bool>(transpose_a_ptr);
  bool transpose_b = GetValue<bool>(transpose_b_ptr);

  if (IsDynamicRank(x_shp) || IsDynamicRank(y_shp)) {
    ShapeVector ret_shape{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(ret_shape);
  }
  const size_t MIN_SHAPE_SIZE = 2;
  if (x_shp.size() < MIN_SHAPE_SIZE || y_shp.size() < MIN_SHAPE_SIZE) {
    MS_EXCEPTION(ValueError) << "MatMul inputs shape size should not less than 2.";
  }
  if (x_shp.size() != y_shp.size()) {
    MS_EXCEPTION(ValueError) << "MatMul shape size error, got x_shape size: " << x_shp.size()
                             << ", y_shape size: " << y_shp.size()
                             << ". In MatMul x_shape size and y_shape size should be equal.";
  }
  auto x_col = x_shp[(transpose_a ? dim_index - 1 : dim_index)];
  auto y_row = y_shp[(transpose_b ? dim_index : dim_index - 1)];
  if (x_col != y_row) {
    MS_EXCEPTION(ValueError) << "MatMul shape error, got x_col: " << x_col << ", y_row: " << y_row
                             << ". In MatMul x_col and y_row should be equal.";
  }

  ShapeVector ret_shape = x_shp;
  ret_shape[dim_index - 1] = x_shp[(transpose_a ? dim_index : dim_index - 1)];
  ret_shape[dim_index] = y_shp[(transpose_b ? dim_index : dim_index - 1)];
  return std::make_shared<abstract::Shape>(ret_shape);
}

TypePtr MatMulFusionInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 0);
  TypePtr x_type = x->element()->GetTypeTrack();
  if (x_type->type_id() == TypeId::kNumberTypeInt8) {
    x_type = kInt32;
  }
  if (primitive->HasAttr("cast_type")) {
    auto out_type = primitive->GetAttr("cast_type");
    MS_EXCEPTION_IF_NULL(out_type);
    if (!out_type->isa<Type>()) {
      MS_EXCEPTION(ValueError) << "MatMul cast_type must be a `Type`";
    }
    x_type = out_type->cast<TypePtr>();
  }
  return x_type;
}
}  // namespace

class MatMulFusionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return MatMulFusionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return MatMulFusionInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(MatMulFusion, prim::kPrimMatMulFusion, MatMulFusionInfer, false);
}  // namespace ops
}  // namespace mindspore

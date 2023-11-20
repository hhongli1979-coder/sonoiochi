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
#include "ops/ops_func_impl/matmul.h"
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"
#include "ops/op_name.h"

namespace mindspore {
namespace ops {
namespace {
bool get_transpose_a(const PrimitivePtr &primitive) {
  bool transpose_a = False;
  if (primitive->HasAttr(kTransposeA)) {
    transpose_a = GetValue<bool>(primitive->GetAttr(kTransposeA));
  }
  return transpose_a;
}

bool get_transpose_b(const PrimitivePtr &primitive) {
  bool transpose_b = False;
  if (primitive->HasAttr(kTransposeB)) {
    transpose_b = GetValue<bool>(primitive->GetAttr(kTransposeB));
  }
  return transpose_b;
}
}  // namespace
BaseShapePtr MatMulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  const auto &x = input_args[0];
  const auto &y = input_args[1];
  const auto &x_shp = x->GetShape()->GetShapeVector();
  const auto &y_shp = y->GetShape()->GetShapeVector();

  bool transpose_a = get_transpose_a(primitive);
  bool transpose_b = get_transpose_b(primitive);

  if (IsDynamicRank(x_shp) || IsDynamicRank(y_shp)) {
    ShapeVector ret_shape{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(ret_shape);
  }

  if (x_shp.size() == 1 && y_shp.size() == 1 && x_shp[0] == 0 && y_shp[0] == 0) {
    ShapeVector ret_shape;
    return std::make_shared<abstract::Shape>(ret_shape);
  }

  const size_t SHAPE_SIZE = 2;
  if (x_shp.size() == SHAPE_SIZE && y_shp.size() == SHAPE_SIZE) {
    auto x_col = x_shp[(transpose_a ? 0 : 1)];
    auto y_row = y_shp[(transpose_b ? 1 : 0)];
    if (x_col != y_row && x_col >= 0 && y_row >= 0) {
      MS_EXCEPTION(ValueError) << "For 'MatMul' the input dimensions must be equal, but got 'x1_col': " << x_col
                               << " and 'x2_row': " << y_row << ".";
    }
    ShapeVector ret_shape;
    auto make_shape = [&transpose_a, &transpose_b](ShapeVector &output, const ShapeVector xshp,
                                                   const ShapeVector yshp) -> void {
      if (!xshp.empty() && !yshp.empty()) {
        output.push_back(xshp[(transpose_a ? 1 : 0)]);
        output.push_back(yshp[(transpose_b ? 0 : 1)]);
      }
      return;
    };
    make_shape(ret_shape, x_shp, y_shp);
    return std::make_shared<abstract::Shape>(ret_shape);
  }

  if (x_shp.size() != y_shp.size() && x_shp.size() == 3) {
    ShapeVector ret_shape{x_shp[0], x_shp[1], y_shp[y_shp.size() - 1]};
    return std::make_shared<abstract::Shape>(ret_shape);
  }
  return nullptr;
}

TypePtr MatMulFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto x = input_args[0];
  auto y = input_args[1];

  auto x_tensor_type = x->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(x_tensor_type);
  auto y_tensor_type = y->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(y_tensor_type);
  TypePtr x_type = x_tensor_type->element();
  TypePtr y_type = y_tensor_type->element();

  if (primitive->HasAttr("cast_type")) {
    auto out_type = primitive->GetAttr("cast_type");
    MS_EXCEPTION_IF_NULL(out_type);
    if (!out_type->isa<Type>()) {
      MS_EXCEPTION(ValueError) << "MatMul cast_type must be a `Type`";
    }
    x_type = out_type->cast<TypePtr>();
  }

  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  std::string device_target = context_ptr->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x", input_args[kInputIndex0]->GetType());
  (void)types.emplace("y", input_args[kInputIndex1]->GetType());
  return x_type;
}
}  // namespace ops
}  // namespace mindspore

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
 * distributed under the License is distributed on an "ASF IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ops/ops_func_impl/batch_matmul.h"
#include <memory>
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
void GetValueForRC(const ValuePtr &value_ptr, const std::vector<int64_t> &shape, const size_t rank,
                   bool *const transpose, int64_t *const row, int64_t *const col) {
  auto transpose_opt = GetScalarValue<bool>(value_ptr);
  if (MS_UNLIKELY(!transpose_opt.has_value())) {
    *row = shape[rank - 1] == shape[rank - 2] ? shape[rank - 1] : abstract::Shape::kShapeDimAny;
    *col = *row;
  } else {
    *transpose = transpose_opt.value();
    *row = (*transpose) ? shape[rank - 1] : shape[rank - 2];
    *col = (*transpose) ? shape[rank - 2] : shape[rank - 1];
  }
}
}  // namespace
BaseShapePtr BatchMatMulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto x_shape = input_args[0]->GetShape()->GetShapeVector();
  auto y_shape = input_args[1]->GetShape()->GetShapeVector();

  if (MS_UNLIKELY(IsDynamicRank(x_shape) || IsDynamicRank(y_shape))) {
    return std::make_shared<abstract::TensorShape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }

  constexpr size_t kMatSize = 2;
  const size_t x_rank = x_shape.size();
  const size_t y_rank = y_shape.size();
  MS_CHECK_VALUE(x_rank >= 2, CheckAndConvertUtils::FormatCheckIntegerMsg("x's rank", SizeToLong(x_rank), kGreaterEqual,
                                                                          2, primitive));
  MS_CHECK_VALUE(y_rank >= 2, CheckAndConvertUtils::FormatCheckIntegerMsg("y's rank", SizeToLong(y_rank), kGreaterEqual,
                                                                          2, primitive));

  ShapeVector x_batch_shape(x_shape.begin(), x_shape.end() - kMatSize);
  ShapeVector y_batch_shape(y_shape.begin(), y_shape.end() - kMatSize);
  ShapeVector out_shape = CalBroadCastShape(x_batch_shape, y_batch_shape, prim_name);

  int64_t x_row{abstract::Shape::kShapeDimAny}, x_col{abstract::Shape::kShapeDimAny};
  bool ta{false};
  GetValueForRC(input_args[2]->GetValue(), x_shape, x_rank, &ta, &x_row, &x_col);
  out_shape.push_back(x_row);

  int64_t y_row{abstract::Shape::kShapeDimAny}, y_col{abstract::Shape::kShapeDimAny};
  bool tb{false};
  GetValueForRC(input_args[3]->GetValue(), y_shape, y_rank, &tb, &y_row, &y_col);
  out_shape.push_back(y_col);

  if (MS_UNLIKELY(x_col != abstract::Shape::kShapeDimAny && y_row != abstract::Shape::kShapeDimAny && x_col != y_row)) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", the row of the input 'y' should be same as the col of the input 'x', with x shape "
                             << x_shape << "(transpose_a=" << ta << "), y shape " << y_shape << "(transpose_b=" << tb
                             << ")";
  }

  return std::make_shared<abstract::TensorShape>(out_shape);
}

TypePtr BatchMatMulFuncImpl::InferType(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type = input_args[0]->GetType();
  return x_type->Clone();
}
}  // namespace ops
}  // namespace mindspore

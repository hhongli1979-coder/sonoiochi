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

#include "ops/ops_func_impl/diagonal.h"
#include <utility>
#include <algorithm>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr DiagonalFuncImpl::InferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) const {
  constexpr size_t kMinDimNum = 2;
  auto prim_name = primitive->name();
  const int64_t input_num = 4;
  const int64_t dyn_shape = abstract::Shape::kShapeDimAny;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           prim_name);
  auto x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  auto x_rank = x_shape.size();
  auto offset_ = GetScalarValue<int64_t>(input_args[kInputIndex1]->GetValue());
  auto dim1_ = GetScalarValue<int64_t>(input_args[kInputIndex2]->GetValue());
  auto dim2_ = GetScalarValue<int64_t>(input_args[kInputIndex3]->GetValue());
  if (IsDynamicRank(x_shape)) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }

  if (!(offset_.has_value() && dim1_.has_value() && dim2_.has_value())) {
    std::vector<int64_t> out_shape_dyn(x_rank - 1, abstract::Shape::kShapeDimAny);
    return std::make_shared<abstract::TensorShape>(std::move(out_shape_dyn));
  }

  int64_t offset = offset_.value();
  int64_t dim1 = dim1_.value();
  int64_t dim2 = dim2_.value();
  CheckAndConvertUtils::CheckInRange<int64_t>("dim1", dim1, kIncludeBoth, {-x_rank, x_rank - 1}, prim_name);
  CheckAndConvertUtils::CheckInRange<int64_t>("dim2", dim2, kIncludeBoth, {-x_rank, x_rank - 1}, prim_name);

  if (x_rank < kMinDimNum) {
    MS_EXCEPTION(ValueError) << "For 'Diagonal', input must be at least 2-dimensional, but got : " << x_rank << ".";
  }
  auto tmp_dim1 = (dim1 < 0) ? dim1 + x_rank : dim1;
  auto tmp_dim2 = (dim2 < 0) ? dim2 + x_rank : dim2;
  if (tmp_dim1 == tmp_dim2) {
    MS_EXCEPTION(ValueError) << "For 'Diagonal', dim1 and dim2 cannot be identical, but got : dim1 =" << dim1
                             << " and dim2 = " << dim2 << ".";
  }
  std::vector<int64_t> out_shape;
  for (size_t tmp_dim = 0; tmp_dim < x_rank; tmp_dim++) {
    if (tmp_dim != tmp_dim1 && tmp_dim != tmp_dim2) {
      out_shape.push_back(x_shape[tmp_dim]);
    }
  }
  int64_t dsize = dyn_shape;
  if (x_shape[tmp_dim1] != dyn_shape && x_shape[tmp_dim2] != dyn_shape) {
    if (offset >= 0) {
      dsize = std::max<int64_t>(std::min(x_shape[tmp_dim1], x_shape[tmp_dim2] - offset), 0);
    } else {
      dsize = std::max<int64_t>(std::min(x_shape[tmp_dim1] + offset, x_shape[tmp_dim2]), 0);
    }
  }
  out_shape.push_back(dsize);
  return std::make_shared<abstract::TensorShape>(out_shape);
}

TypePtr DiagonalFuncImpl::InferType(const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const {
  auto x_dtype = input_args[kInputIndex0]->GetType();
  return x_dtype->Clone();
}
}  // namespace ops
}  // namespace mindspore

/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/split_v.h"

#include <algorithm>
#include <memory>
#include <vector>
#include <utility>

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/container.h"
#include "ir/primitive.h"
#include "ir/value.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/array_ops.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr SplitVFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto x_shape = input_args[kInputIndex0]->GetShape();
  const auto &in_shape = x_shape->GetShapeVector();

  auto x_rank = SizeToLong(in_shape.size());
  MS_CHECK_VALUE(x_rank >= 1, CheckAndConvertUtils::FormatCheckIntegerMsg("x_rank", SizeToLong(x_rank), kGreaterEqual,
                                                                          1, primitive));

  auto split_dim_value = input_args[kInputIndex2]->GetValue();
  auto split_dim_opt = GetScalarValue<int64_t>(split_dim_value);
  if (!split_dim_opt.has_value()) {
    MS_EXCEPTION(ArgumentError) << "For '" << prim_name << "', 'split_dim' should be not none.";
  }
  auto split_dim = split_dim_opt.value();
  MS_CHECK_VALUE(
    -x_rank <= split_dim && split_dim < x_rank,
    CheckAndConvertUtils::FormatCheckInRangeMsg("split_dim", split_dim, kIncludeLeft, {-x_rank, x_rank}, primitive));
  if (split_dim < 0) {
    split_dim += x_rank;
  }

  auto num_split_value = input_args[kInputIndex3]->GetValue();
  auto num_split_opt = GetScalarValue<int64_t>(num_split_value);
  if (!num_split_opt.has_value()) {
    MS_EXCEPTION(ArgumentError) << "For '" << prim_name << "', 'num_split' should be not none.";
  }
  const auto num_split = num_split_opt.value();
  MS_CHECK_VALUE(num_split >= 1,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("num_split", num_split, kGreaterEqual, 1, primitive));

  auto size_splits_value = input_args[kInputIndex1]->GetValue();
  auto size_splits_opt = GetArrayValue<int64_t>(size_splits_value);
  if (!size_splits_opt.has_value()) {
    MS_EXCEPTION(ArgumentError) << "For '" << prim_name << "', 'size_splits' should be not none.";
  }
  const auto &size_splits_array = size_splits_opt.value();
  if (size_splits_array.HasUnknownValue()) {
    MS_EXCEPTION(ArgumentError) << "For '" << prim_name << "', 'size_splits' should not have unknown value.";
  }
  const auto &size_splits_const = size_splits_array.ToVector();
  std::vector<int64_t> size_splits = size_splits_const;
  MS_CHECK_VALUE(num_split == SizeToLong(size_splits.size()),
                 CheckAndConvertUtils::FormatCheckIntegerMsg("num_split", num_split, kEqual,
                                                             SizeToLong(size_splits.size()), primitive));

  if (IsDynamicRank(in_shape)) {
    std::vector<abstract::BaseShapePtr> out_shape_tuple;
    for (int64_t i = 0; i < num_split; i++) {
      auto shape = std::vector<int64_t>{abstract::Shape::kShapeRankAny};
      abstract::TensorShapePtr out_shape = std::make_shared<abstract::TensorShape>(shape);
      out_shape_tuple.push_back(out_shape);
    }
    return std::make_shared<abstract::TupleShape>(std::move(out_shape_tuple));
  }

  auto shape_of_split_dim = in_shape[LongToSize(split_dim)];
  if (shape_of_split_dim == abstract::Shape::kShapeDimAny) {
    MS_EXCEPTION(ArgumentError) << "For '" << prim_name << "', the input shape of 'split_dim' should not be ValueAny.";
  }
  auto default_idx = std::find(size_splits.begin(), size_splits.end(), -1);
  if (default_idx == size_splits.end()) {
    int64_t sum_of_size_splits = 0;
    for (int64_t i = 0; i < num_split; i++) {
      MS_CHECK_VALUE(0 <= size_splits[LongToSize(i)] && size_splits[LongToSize(i)] <= shape_of_split_dim,
                     CheckAndConvertUtils::FormatCheckInRangeMsg("elements of size_splits", size_splits[LongToSize(i)],
                                                                 kIncludeBoth, {0, shape_of_split_dim}, primitive));
      sum_of_size_splits += size_splits[LongToSize(i)];
    }
    MS_CHECK_VALUE(sum_of_size_splits == shape_of_split_dim,
                   CheckAndConvertUtils::FormatCheckIntegerMsg("sum of size_splits", sum_of_size_splits, kEqual,
                                                               shape_of_split_dim, primitive));
  } else {
    (void)size_splits.erase(default_idx);
    auto excessive_default_idx = std::find(size_splits.begin(), size_splits.end(), -1);
    if (excessive_default_idx != size_splits.end()) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "', 'size_splits' default value can contain only one -1, but got more than one.";
    } else {
      int64_t sum_of_size_splits = 0;
      for (int64_t i = 0; i < num_split - 1; i++) {
        MS_CHECK_VALUE(
          0 <= size_splits[LongToSize(i)] && size_splits[LongToSize(i)] <= shape_of_split_dim,
          CheckAndConvertUtils::FormatCheckInRangeMsg("elements of size_splits", size_splits[LongToSize(i)],
                                                      kIncludeBoth, {0, shape_of_split_dim}, primitive));
        sum_of_size_splits += size_splits[LongToSize(i)];
      }
      auto default_value = shape_of_split_dim - sum_of_size_splits;
      (void)size_splits.insert(default_idx, default_value);
    }
  }

  std::vector<abstract::BaseShapePtr> shape_tuple;
  for (int64_t i = 0; i < num_split; i++) {
    ShapeVector shape = in_shape;
    if (in_shape[LongToSize(split_dim)] != abstract::Shape::kShapeDimAny) {
      shape[LongToSize(split_dim)] = size_splits[LongToSize(i)];
    }
    abstract::TensorShapePtr out_shape = std::make_shared<abstract::TensorShape>(shape);
    shape_tuple.push_back(out_shape);
  }
  return std::make_shared<abstract::TupleShape>(std::move(shape_tuple));
}

TypePtr SplitVFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto num_split_value = input_args[kInputIndex3]->GetValue();
  auto num_split_opt = GetScalarValue<int64_t>(num_split_value);
  if (!num_split_opt.has_value()) {
    MS_EXCEPTION(ArgumentError) << "For '" << prim_name << "', 'num_split' should be not none.";
  }
  const auto num_split = num_split_opt.value();

  auto infer_type = input_args[0]->GetType();
  std::vector<TypePtr> type_tuple;
  for (int64_t i = 0; i < num_split; i++) {
    type_tuple.push_back(infer_type);
  }
  return std::make_shared<Tuple>(type_tuple);
}

}  // namespace ops
}  // namespace mindspore

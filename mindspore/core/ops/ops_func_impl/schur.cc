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

#include <memory>
#include <vector>
#include <algorithm>
#include "ir/anf.h"
#include "util/log_adapter.h"
#include "utils/shape_utils.h"
#include "abstract/dshape.h"
#include "ops/op_utils.h"
#include "ops/ops_func_impl/schur.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
BaseShapePtr SchurFuncImpl::InferShape(const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const {
  // get input shape
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]->GetShape());
  auto input_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  // if input is dynamicRank 
  if (IsDynamicRank(input_shape)) {
    auto unknow_rank_q = std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
    auto unknow_rank_r = std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{unknow_rank_q, unknow_rank_r});
  }
  const int64_t kDimLeastDim = 2;
  MS_CHECK_VALUE(input_shape.size() >= kDimLeastDim, "The input matrix must be at least two dimensions");
  // if input is not dynamicRank, check input if a squqre
  auto input_rank = SizeToLong(input_shape.size());
  const constexpr int64_t kNumber1 = 1;
  const constexpr int64_t kNumber2 = 2;
  MS_CHECK_VALUE(input_shape[LongToSize(input_rank - kNumber1)] == input_shape[LongToSize(input_rank - kNumber2)],
                CheckAndConvertUtils::FormatCheckIntegerMsg("row size", input_shape[LongToSize(input_rank - kNumber1)], kEqual,
                                                            input_shape[LongToSize(input_rank - kNumber2)], primitive)); 
  std::vector<int64_t> out_dims(input_shape.begin(), input_shape.end());
  auto t_shape = std::make_shared<abstract::TensorShape>(out_dims);
  auto u_shape = std::make_shared<abstract::TensorShape>(out_dims);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{t_shape, u_shape});
}

TypePtr SchurFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);
  return std::make_shared<Tuple>(std::vector<TypePtr>{input_type, input_type});
}
}  // namespace mindspore::ops

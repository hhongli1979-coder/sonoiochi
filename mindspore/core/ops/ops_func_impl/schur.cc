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
  // if input is not dynamicRank, check input if a squqre
  auto input_rank = SizeToLong(input_shape.size())
  MS_CHECK_VALUE(in_shape[LongToSize(input_rank - KNumber1)] == in_shape[LongToSize(input_rank - KNumber2)],
                CheckAndConvertUtils::FormatCheckIntegerMsg("row size", in_shape[LongToSize(input_rank - KNumber1)], kEqual,
                                                            in_shape[LongToSize(input_rank - KNumber2)], primitive)); 
                                                            
  MS_CHECK_VALUE(input_shape[] == input_shape[kInputIndex0], "The input matrix must be at least two dimensions");
  ShapeVector t_shape = std::make_shared<abstract::TensorShape>(input_shape);
  ShapeVector u_shape = std::make_shared<abstract::TensorShape>(input_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{t_shape, u_shape});

  auto q_shape = std::make_shared<abstract::TensorShape>(out_q_dims);
  auto r_shape = std::make_shared<abstract::TensorShape>(out_r_dims);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{q_shape, r_shape});
}

TypePtr QrFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);
  return std::make_shared<Tuple>(std::vector<TypePtr>{input_type, input_type});
}
}  // namespace mindspore::ops

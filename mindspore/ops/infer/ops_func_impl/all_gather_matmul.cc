/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/all_gather_matmul.h"

#include <memory>
#include <vector>
#include <map>
#include <string>

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/number.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/base/type_id.h"
#include "mindapi/helper.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ops/op_def/op_name.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "mindspore/ops/common/index_enum.h"

namespace mindspore {
namespace ops {
using namespace mindspore::ops::common;

BaseShapePtr AllGatherMatmulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive); // todo 去掉试试
  auto op_name = primitive->name();
  auto x1_shape = input_args[kAllGatherMatmulInputX1Index]->GetShape()->GetShapeVector();
  auto x2_shape = input_args[kAllGatherMatmulInputX2Index]->GetShape()->GetShapeVector();
  auto trans_x1 = GetValue<bool>(input_args[kAllGatherMatmulInputTransX1Index]->GetValue());
  auto trans_x2 = GetValue<bool>(input_args[kAllGatherMatmulInputTransX2Index]->GetValue());
  auto x1_row = trans_x1 ? 1 : 0;
  auto x1_col = trans_x1 ? 0 : 1;
  auto x2_row = trans_x2 ? 1 : 0;
  auto x2_col = trans_x2 ? 0 : 1;
  constexpr size_t kX1X2Rank = 2;

  if (x1_shape.size() != kX1X2Rank || x2_shape.size() != kX1X2Rank) {
    MS_LOG(EXCEPTION) << op_name << ": The rank both of x1 and x2 must be " << kX1X2Rank << ", but got "
                      << x1_shape.size() << " and " << x2_shape.size();
  }

  if (x1_shape[x1_col] != x2_shape[x2_row]) {
    MS_LOG(EXCEPTION) << op_name << ": The column of x1 and the row of x2 must be equal, but got " << x1_shape[x1_col]
                      << " and " << x2_shape[x2_row];
  }

  auto rank_size = GetValue<int64_t>(input_args[kAllGatherMatmulInputRankSizeIndex]->GetValue());
  if (rank_size <= 0) {
    MS_LOG(EXCEPTION) << op_name << ": rank_size must be a positive integer, but got " << rank_size;
  }

  abstract::BaseShapePtrList output_shape_ptr_list(kAllGatherMatmulOutputNum);
  ShapeVector y_shape = {x1_shape[x1_row] * rank_size, x2_shape[x2_col]};
  output_shape_ptr_list[kAllGatherMatmulOutputYIndex] = std::make_shared<abstract::Shape>(y_shape);
  ShapeVector gather_out_shape = {x1_shape[x1_row] * rank_size, x1_shape[x1_col]};
  output_shape_ptr_list[kAllGatherMatmulOutputGatherOutIndex] = std::make_shared<abstract::Shape>(gather_out_shape);
  return std::make_shared<abstract::TupleShape>(output_shape_ptr_list);
}

TypePtr AllGatherMatmulFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();
  const std::set valid_types = {kFloat16, kBFloat16};

  std::map<std::string, TypePtr> types;
  (void)types.emplace("x1", input_args[kAllGatherMatmulInputX1Index]->GetType());
  (void)types.emplace("x2", input_args[kAllGatherMatmulInputX2Index]->GetType());
  auto type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);

  if (input_args[kAllGatherMatmulInputBiasIndex]->GetType()->type_id() != kMetaTypeNone) {
    MS_LOG(EXCEPTION) << op_name << ": bias must not be None";
  }

  TypePtrList output_type_ptr_list(kAllGatherMatmulOutputNum);
  output_type_ptr_list[kAllGatherMatmulOutputYIndex] = std::make_shared<TensorType>(type);
  output_type_ptr_list[kAllGatherMatmulOutputGatherOutIndex] = std::make_shared<TensorType>(type);
  return std::make_shared<Tuple>(output_type_ptr_list);
}
}  // namespace ops
}  // namespace mindspore

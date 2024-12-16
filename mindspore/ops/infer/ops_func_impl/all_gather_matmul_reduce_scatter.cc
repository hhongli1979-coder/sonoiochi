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

#include "mindspore/ops/infer/ops_func_impl/all_gather_matmul_reduce_scatter.h"

#include <set>
#include <string>
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
static constexpr ShapeValueDType kShapeRankAny = mindspore::abstract::Shape::kShapeRankAny;
static constexpr ShapeValueDType kShapeDimAny = mindspore::abstract::Shape::kShapeDimAny;

ShapeArray AllGatherMatmulReduceScatterFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                            const InferInfoPtrList &input_infos) const {
  // TODO
  auto op_name = primitive->name();
  MS_LOG(INFO) << op_name << ": do inferShape.";
  auto &input_tensor = input_infos[kAllGatherMatmulReduceScatterInputInputIndex];
  auto &x2_tensor = input_infos[kAllGatherMatmulReduceScatterInputX2Index];
  auto transpose_a = GetValue<bool>(primitive->GetAttr("transpose_a"));
  auto transpose_b = GetValue<bool>(primitive->GetAttr("transpose_b"));

  auto input_shape = input_tensor->GetShape();
  auto x2_shape = x2_tensor->GetShape();
  auto input_row = 0;
  auto input_col = 1;
  auto x2_row = 0;
  auto x2_col = 1;
  size_t supported_rank = 2;
  if (transpose_a) {
    input_row = 1;
    input_col = 0;
  }
  if (transpose_b) {
    x2_row = 1;
    x2_col = 0;
  }
  CheckRank(input_tensor, supported_rank, op_name, "input");
  CheckRank(x2_tensor, supported_rank, op_name, "x2");
  auto input_row_known = IsShapeKnown(input_tensor, input_row);
  auto input_col_known = IsShapeKnown(input_tensor, input_col);
  auto x2_row_known = IsShapeKnown(x2_tensor, x2_row);
  auto x2_col_known = IsShapeKnown(x2_tensor, x2_col);

  if (input_col_known && x2_row_known && input_shape[input_col] != x2_shape[x2_row]) {
    MS_LOG(EXCEPTION) << op_name << ": The column of input and the row of x2 must be equal, but the column of input is "
                      << input_shape[input_col] << " and the row of x2 is " << x2_shape[x2_row];
  }

  auto world_size = GetValue<int64_t>(primitive->GetAttr("rank_size"));
  auto group = GetValue<std::string>(primitive->GetAttr("group"));
  CheckWorldSize(group, world_size, op_name);
  auto ag_dim = GetValue<int64_t>(primitive->GetAttr("ag_dim"));
  auto rs_dim = GetValue<int64_t>(primitive->GetAttr("rs_dim"));
  if (ag_dim * rs_dim != world_size) {
    MS_LOG(EXCEPTION) << op_name << ": world_size must be equal to the product of ag_dim and ag_dim, but world_size is "
                      << world_size << ", the ag_dim is " << ag_dim << ", and the rs_dim is " << rs_dim;
  }

  ShapeVector output_shape(2);  // The rank of output is 2.
  output_shape[0] = input_row_known ? input_shape[input_row] * ag_dim / rs_dim : kShapeDimAny;
  output_shape[1] = x2_col_known ? x2_shape[x2_col] : kShapeDimAny;
  if (input_row_known && output_shape[0] % rs_dim != 0) {
    MS_LOG(EXCEPTION) << op_name << ": rs_dim must be a divisor of the inferred output_shape.shape[0], but rs_dim is "
                      << rs_dim << " and inferred output_shape.shape[0] is " << output_shape[0];
  }
  return {output_shape};
}

std::vector<TypeId> AllGatherMatmulReduceScatterFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                    const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  MS_LOG(INFO) << op_name << ": do inferType.";
  auto input_type = input_infos[kAllGatherMatmulReduceScatterInputInputIndex]->GetType();
  auto x2_type = input_infos[kAllGatherMatmulReduceScatterInputX2Index]->GetType();

  if (input_type != x2_type) {
    MS_LOG(EXCEPTION) << op_name << ": the dtype of input and the dtype of x2 must be the same, "
                      << "but the dtype of input is " << input_type << " and the dtype of x2 is " << x2_type;
  }

  return {input_type};
}
}  // namespace ops
}  // namespace mindspore

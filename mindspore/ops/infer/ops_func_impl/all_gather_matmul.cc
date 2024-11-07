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

#include "mindspore/ops/infer/ops_func_impl/all_gather_matmul.h"

#include "mindspore/ccsrc/include/backend/distributed/collective/collective_manager.h"
#include "mindspore/core/include/utils/check_convert_utils.h"
#include "mindspore/ops/common/index_enum.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
using namespace mindspore::ops::common;

constexpr ShapeValueDType kShapeRankAny = mindspore::abstract::Shape::kShapeRankAny;
constexpr ShapeValueDType kShapeDimAny = mindspore::abstract::Shape::kShapeDimAny;
const std::set<TypeId> valid_types = {kNumberTypeFloat16, kNumberTypeBFloat16};

ShapeArray AllGatherMatmulFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();

  auto &self_tensor = input_infos[kAllGatherMatmulInputSelfIndex];
  auto &x2_tensor = input_infos[kAllGatherMatmulInputX2Index];
  auto trans_self_optional = input_infos[kAllGatherMatmulInputTransSelfIndex]->GetScalarValue<bool>();
  auto trans_x2_optional = input_infos[kAllGatherMatmulInputTransX2Index]->GetScalarValue<bool>();
  auto group_optional = input_infos[kAllGatherMatmulInputGroupIndex]->GetScalarValue<std::string>();
  auto world_size_optional = input_infos[kAllGatherMatmulInputWorldSizeIndex]->GetScalarValue<int64_t>();
  auto gather_output_optional = input_infos[kAllGatherMatmulInputGatherOutputIndex]->GetScalarValue<bool>();

  auto self_shape = self_tensor->GetShape();
  auto x2_shape = x2_tensor->GetShape();
  int self_row, self_col, x2_row, x2_col;
  if (trans_self_optional.has_value()) {
    auto trans_self = trans_self_optional.value();
    self_row = trans_self ? 1 : 0;
    self_col = trans_self ? 0 : 1;
  }
  if (trans_x2_optional.has_value()) {
    auto trans_x2 = trans_x2_optional.value();
    x2_row = trans_x2 ? 1 : 0;
    x2_col = trans_x2 ? 0 : 1;
  }
  auto self_row_known = !self_tensor->IsDynamicRank() && trans_self_optional.has_value() && self_shape[self_row] != kShapeDimAny;
  auto self_col_known = !self_tensor->IsDynamicRank() && trans_self_optional.has_value() && self_shape[self_col] != kShapeDimAny;
  auto x2_row_known = !x2_tensor->IsDynamicRank() && trans_x2_optional.has_value() && x2_shape[x2_row] != kShapeDimAny;
  auto x2_col_known = !x2_tensor->IsDynamicRank() && trans_x2_optional.has_value() && x2_shape[x2_col] != kShapeDimAny;

  if (self_col_known && x2_row_known && self_shape[self_col] != x2_shape[x2_row]) {
    MS_LOG(EXCEPTION) << op_name << ": The column of self and the row of x2 must be equal, but the column of self is " << self_shape[self_col]
                      << " and the row of x2 is " << x2_shape[x2_row];
  }

  MS_ASSERT(group_optional.has_value());
  MS_ASSERT(world_size_optional.has_value());
  auto group = group_optional.value();
  auto world_size = world_size_optional.value();
  const auto &collective_manager = mindspore::distributed::collective::CollectiveManager::instance();
  if (collective_manager->initialized()) {
    auto expected_world_size = collective_manager->GetLocalGroupSize(group);
    if (world_size != expected_world_size) {
      MS_LOG(EXCEPTION) << op_name << ": world_size must be " << expected_world_size << ", but got " << world_size;
    }
  }

  ShapeVector output_shape(2);
  output_shape[0] = self_row_known ? self_shape[self_row] * world_size : kShapeDimAny;
  output_shape[1] = x2_col_known ? x2_shape[x2_col] : kShapeDimAny;

  ShapeVector gather_out_shape = {kShapeRankAny};
  if (gather_output_optional.has_value()) {
    gather_out_shape = {0};
    if (gather_output_optional.value()) {
      gather_out_shape = {kShapeDimAny, kShapeDimAny};
      if (self_row_known) {
        gather_out_shape[0] = self_shape[self_row] * world_size;
      }
      if (self_col_known) {
        gather_out_shape[1] = self_shape[self_col];
      } else if (x2_row_known) {
        gather_out_shape[1] = x2_shape[x2_row];
      }
    }
  }

  return {output_shape, gather_out_shape};
}

std::vector<TypeId> AllGatherMatmulFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();

  auto self_type = input_infos[kAllGatherMatmulInputSelfIndex]->GetType();
  auto x2_type = input_infos[kAllGatherMatmulInputX2Index]->GetType();

  CheckAndConvertUtils::CheckTypeIdValid("self", self_type, valid_types, op_name);
  CheckAndConvertUtils::CheckTypeIdValid("x2", x2_type, valid_types, op_name);
  if (self_type != x2_type) {
    MS_LOG(EXCEPTION) << op_name << ": the dtype of self and the dtype of x2 must be the same.";
  }
  if (!input_infos[kAllGatherMatmulInputBiasIndex]->IsNone()) {
    MS_LOG(EXCEPTION) << op_name << ": bias must be None.";
  }

  return {self_type, self_type};
}
}  // namespace ops
}  // namespace mindspore

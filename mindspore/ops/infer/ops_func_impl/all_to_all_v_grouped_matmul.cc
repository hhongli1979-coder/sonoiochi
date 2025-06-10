/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/all_to_all_v_grouped_matmul.h"

#include <vector>
#include "ops/ops_func_impl/op_func_impl.h"
#include "mindapi/helper.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
int64_t GetRecvCountsAccumulation(const InferInfoPtr &info) {
  auto recv_counts = info->GetArrayValue<int64_t>();
  int64_t output_numel = 0;
  for (auto count : recv_counts.value().ToVector()) {
    if (count < 0) {
      output_numel = abstract::Shape::kShapeDimAny;
      break;
    }
    output_numel += count;
  }
  return output_numel;
}
}  // namespace

ShapeVector AllToAllVGroupedMatmulFuncImpl::InferGMMY(const PrimitivePtr &primitive,
                                                      const InferInfoPtrList &input_infos) const {
  const auto &gmm_x = input_infos[idxes_.gmm_x];
  const auto &gmm_weight = input_infos[idxes_.gmm_weight];
  auto gmm_x_shape = gmm_x->GetShape();
  auto gmm_weight_shape = gmm_weight->GetShape();
  if (!gmm_x->IsDynamic() && !gmm_x->IsDynamicRank() && !gmm_weight->IsDynamic() && !gmm_weight->IsDynamicRank()) {
    if (gmm_x_shape[kDim1] != gmm_weight_shape[kDim1]) {
      MS_LOG(EXCEPTION)
        << "For '" << primitive->name()
        << "', gmm_x shape should be [BSK,H] and gmm_weight shape should be [e,H,N], but got gmm_x shape: "
        << gmm_x_shape << ", gmm_weight shape:" << gmm_weight_shape;
    }

    auto expert_token_num = input_infos[idxes_.expert_token_num]->GetShape();
    auto world_size = input_infos[idxes_.world_size]->GetScalarValue<int64_t>();
    if (world_size.has_value()) {
      if (LongMulWithOverflowCheck(gmm_weight_shape[kDim0], world_size.value()) != expert_token_num[kDim0]) {
        MS_LOG(EXCEPTION) << "For '" << primitive->name()
                          << "', export_token_num shape should be e*world_size, but got export_token_num shape is "
                          << expert_token_num << ", e is " << gmm_weight_shape[kDim0]
                          << ", world size:" << world_size.value();
      }
    } else {
      MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', input world_size is not be set.";
    }
  }

  int64_t output_numel = GetRecvCountsAccumulation(input_infos[idxes_.recv_counts]);

  if (MS_UNLIKELY(gmm_x->IsDynamicRank())) {
    return ShapeVector{abstract::TensorShape::kShapeRankAny};
  } else {
    auto back_shape = gmm_weight->IsDynamicRank() ? abstract::TensorShape::kShapeDimAny : gmm_weight_shape.back();
    return ShapeVector{output_numel, back_shape};
  }
}

ShapeVector AllToAllVGroupedMatmulFuncImpl::InferMMY(const PrimitivePtr &primitive,
                                                     const InferInfoPtrList &input_infos) const {
  const auto &mm_x = input_infos[idxes_.mm_x];
  const auto &mm_weight = input_infos[idxes_.mm_weight];
  auto mm_x_shape = mm_x->GetShape();
  auto mm_weight_shape = mm_weight->GetShape();
  if (!mm_x->IsDynamic() && !mm_x->IsDynamicRank() && !mm_weight->IsDynamic() && !mm_weight->IsDynamicRank()) {
    if (mm_x_shape[kDim1] != mm_weight_shape[kDim0]) {
      MS_LOG(EXCEPTION) << "For '" << primitive->name()
                        << "', mm_x shape should be [BS,H] and mm_weight shape should be [H,N], but got mm_x shape: "
                        << mm_x_shape << ", mm_weight shape:" << mm_weight_shape;
    }
  }

  if (MS_UNLIKELY(mm_x->IsDynamicRank())) {
    return ShapeVector{abstract::TensorShape::kShapeRankAny};
  } else {
    ShapeVector res_shape = mm_x_shape;
    res_shape.back() = mm_weight->IsDynamicRank() ? abstract::TensorShape::kShapeDimAny : mm_weight_shape.back();
    return res_shape;
  }
}

ShapeVector AllToAllVGroupedMatmulFuncImpl::InferAllGatherOut(const PrimitivePtr &primitive,
                                                              const InferInfoPtrList &input_infos) const {
  auto gmm_weight_shape = input_infos[idxes_.gmm_weight]->GetShape();
  if (MS_UNLIKELY(IsDynamicRank(gmm_weight_shape))) {
    return ShapeVector{abstract::TensorShape::kShapeRankAny};
  }
  return ShapeVector{gmm_weight_shape[0]};
}
ShapeVector AllToAllVGroupedMatmulFuncImpl::InferAllToAllVOut(const PrimitivePtr &primitive,
                                                              const InferInfoPtrList &input_infos) const {
  auto gmm_x_shape = input_infos[idxes_.gmm_x]->GetShape();
  if (MS_UNLIKELY(IsDynamicRank(gmm_x_shape))) {
    return ShapeVector{abstract::TensorShape::kShapeRankAny};
  }
  ShapeVector res_shape = gmm_x_shape;
  res_shape[0] = GetRecvCountsAccumulation(input_infos[idxes_.recv_counts]);
  return res_shape;
}

/*
 * gmmX:(BSK,H)
 * gmmWeight:(e,H,N1)
 * exportTokenNum:(e*WorldSize)
 * mmX:(BS,H)
 * mmWeight:(H,N2)
 * gmmY:(A,N1)
 * mmY:(BS,N2)
 * allGatherOut:(e)
 * allToAllVOut:(A,H)
 * e: the number of experts on a single card.
 * A: The cumulative sum of `recvCounts`.
 * */
ShapeArray AllToAllVGroupedMatmulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                      const InferInfoPtrList &input_infos) const {
  ShapeArray output_shapes;
  (void)output_shapes.emplace_back(InferGMMY(primitive, input_infos));
  (void)output_shapes.emplace_back(InferMMY(primitive, input_infos));
  (void)output_shapes.emplace_back(InferAllGatherOut(primitive, input_infos));
  (void)output_shapes.emplace_back(InferAllToAllVOut(primitive, input_infos));
  return output_shapes;
}

TypeIdList AllToAllVGroupedMatmulFuncImpl::InferType(const PrimitivePtr &primitive,
                                                     const InferInfoPtrList &input_infos) const {
  TypeIdList output_types;
  const std::set<TypeId> valid_dtype_set = {kNumberTypeBFloat16, kNumberTypeFloat16};
  const auto &prim_name = primitive->name();
  auto gmm_x_type = input_infos[idxes_.gmm_x]->GetType();
  auto gmm_weight_type = input_infos[idxes_.gmm_weight]->GetType();
  auto export_token_num_type = input_infos[idxes_.expert_token_num]->GetType();

  const auto name = primitive->name();
  CheckAndConvertUtils::CheckTypeIdsSame("gmm_x and gmm_weight", {gmm_x_type, gmm_weight_type}, name);
  CheckAndConvertUtils::CheckTypeIdValid("gmm_x", gmm_x_type, valid_dtype_set, prim_name);
  CheckAndConvertUtils::CheckTypeIdValid("export_token_num", export_token_num_type, {kNumberTypeInt64}, prim_name);

  auto mm_x_type = input_infos[idxes_.mm_x]->GetType();
  auto mm_weight_type = input_infos[idxes_.mm_weight]->GetType();
  CheckAndConvertUtils::CheckTypeIdsSame("mm_x and mm_weight", {mm_x_type, mm_weight_type}, name);
  CheckAndConvertUtils::CheckTypeIdValid("mm_x", mm_x_type, valid_dtype_set, prim_name);

  (void)output_types.emplace_back(gmm_x_type);
  (void)output_types.emplace_back(mm_x_type);
  (void)output_types.emplace_back(export_token_num_type);
  (void)output_types.emplace_back(gmm_x_type);
  return output_types;
}

}  // namespace ops
}  // namespace mindspore

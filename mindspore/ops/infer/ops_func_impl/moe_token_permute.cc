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

#include "infer/ops_func_impl/moe_token_permute.h"
#include <algorithm>
#include <memory>
#include <set>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kmaxsize = 2;

constexpr size_t ktokens_ = 0;
constexpr size_t kindices_ = 1;
}  // namespace

BaseShapePtr MoeTokenPermuteFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto tokens_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[ktokens_]->GetShape());
  auto indices_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kindices_]->GetShape());
  auto tokens_shp = tokens_shape_map[kShape];
  auto indices_shp = indices_shape_map[kShape];
  std::vector<BaseShapePtr> shapes_list;
  if (IsDynamicRank(tokens_shp) || IsDynamicRank(indices_shp)) {
    auto any_shape =
      std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::TensorShape::kShapeRankAny});
    shapes_list = {any_shape, any_shape};
    return std::make_shared<abstract::TupleShape>(shapes_list);
  }

  const int64_t NUM_TOKENS = tokens_shp[0];
  const int64_t HIDDEN_SIZE = tokens_shp[1];
  const int64_t TOP_K = indices_shp[1];
  auto num_out_tokens_scalar = GetScalarValue<int64_t>(input_args[kInputIndex2]->GetValue());
  if (num_out_tokens_scalar.has_value()) {
    auto num_out_tokens = num_out_tokens_scalar.value();
    ShapeVector paddedModeOptionalOut = {std::min(NUM_TOKENS * TOP_K, num_out_tokens), H};
    ShapeVector sortedIndicesOut = {
      NUM_TOKENS * TOP_K,
    };
    (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(paddedModeOptionalOut));
    (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(sortedIndicesOut));
  } else {
    ShapeVector paddedModeOptionalOut = abstract::Shape::kShapeDimAny;
    ShapeVector sortedIndicesOut = {
      NUM_TOKENS * TOP_K,
    };
    (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(paddedModeOptionalOut));
    (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(sortedIndicesOut));
  }
  return std::make_shared<abstract::TupleShape>(shapes_list);
}

TypePtr MoeInitRoutingFuncImpl::InferType(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) const {
  const auto &prim_name = primitive->name();
  const std::set<TypePtr> tensor_valid_types = {kBFloat16};
  const std::set<TypePtr> indices_valid_types = {kInt32, kInt64};
  const auto &tokens_type = input_args[ktokens_]->GetType();
  MS_EXCEPTION_IF_NULL(tokens_type);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("tokens", tokens_type, tensor_valid_types, prim_name);

  const auto &indices_type = input_args[kindices_]->GetType();
  MS_EXCEPTION_IF_NULL(indices_type);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", indices_type, indices_valid_types, prim_name);

  std::vector<TypePtr> types_list;
  const auto &sortedIndices_type = std::make_shared<TensorType>(kInt32);
  types_list = {tokens_type, sortedIndices_type};
  return std::make_shared<Tuple>(types_list);
}
}  // namespace ops
}  // namespace mindspore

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

#include "infer/ops_func_impl/scaled_dot_product_attention.h"
#include <algorithm>
#include <memory>
#include <set>
#include <utility>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t minTensorDim = 2;
void CheckSDPAInputsShape(const PrimitivePtr &primitive, const ShapeVector &query_shape, const ShapeVector &key_shape,
                          const ShapeVector &value_shape) {
  if (query_shape.size() < minTensorDim || key_shape.size() < minTensorDim || value_shape.size() < minTensorDim) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << "', The dim of query/key/value must be greater than 2. But got query_shape: " << query_shape
                      << ", key_shape: " << key_shape << ", value_shape: " << value_shape << ".";
  }
  if (query_shape.back() != key_shape.back() ||
      key_shape[key_shape.size() - kIndex2] != value_shape[value_shape.size() - kIndex2]) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << ", the last dim of query and key or the penultimate dim of key and value must be equal."
                      << " But got query_shape: " << query_shape << ", key_shape: " << key_shape
                      << ", value_shape: " << value_shape << ".";
  }
}
}  // namespace

ShapeArray ScaledDotProductAttentionFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const InferInfoPtrList &input_infos) const {
  //   const auto &prim_name = primitive->name();
  auto &query = input_infos[kInputIndex0];
  auto &key = input_infos[kInputIndex1];
  auto &value = input_infos[kInputIndex2];
  auto &attn_mask = input_infos[kInputIndex3];
  auto &is_causal = input_infos[kInputIndex5];
  auto is_causal_value = is_causal->GetScalarValueWithCheck<bool>();
  if (is_causal_value && !attn_mask->IsNone()) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', `attn_mask` should be None when `is_causal` is True. ";
  }

  if (query->IsDynamicRank() || value->IsDynamicRank() || key->IsDynamicRank()) {
    return {{abstract::Shape::kShapeRankAny}};
  }
  auto query_shape = query->GetShape();
  auto key_shape = key->GetShape();
  auto value_shape = value->GetShape();
  CheckSDPAInputsShape(primitive, query_shape, key_shape, value_shape);
  ShapeVector output_shape = query_shape;
  output_shape.back() = value_shape.back();
  return {output_shape};
}

std::vector<TypeId> ScaledDotProductAttentionFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                 const InferInfoPtrList &input_infos) const {
  const auto &prim_name = primitive->name();
  const auto query_type = input_infos[kInputIndex0]->GetType();
  const auto key_type = input_infos[kInputIndex1]->GetType();
  const auto value_type = input_infos[kInputIndex2]->GetType();
  std::vector<TypeId> types;
  (void)types.emplace_back(query_type);
  (void)types.emplace_back(key_type);
  (void)types.emplace_back(value_type);
  const std::set<TypeId> valid_types = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16};
  (void)CheckAndConvertUtils::CheckTypeIdsSame("query/key/value", types, prim_name);
  (void)CheckAndConvertUtils::CheckTypeIdValid("query/key/value", query_type, valid_types, prim_name);
  return {query_type};
}
}  // namespace ops
}  // namespace mindspore

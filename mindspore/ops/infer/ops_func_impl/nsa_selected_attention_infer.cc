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

#include "infer/ops_func_impl/nsa_selected_attention_infer.h"

#include <set>
#include <string>
#include "abstract/ops/primitive_infer_map.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "mindspore/ops/op_def/op_enum.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "mindapi/helper.h"

namespace mindspore {
namespace ops {
int32_t NsaSelectedAttentionInferFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                           const InferInfoPtrList &input_infos) const {
  auto &query = input_infos[kNsaSelectedAttentionInferQueryIndex];
  auto &key = input_infos[kNsaSelectedAttentionInferKeyIndex];
  auto &value = input_infos[kNsaSelectedAttentionInferValueIndex];

  if (!query->IsNone() && !query->IsDynamicRank()) {
    MS_CHECK_VALUE(!query->GetShape().empty(), "For NsaSelectedAttentionInfer, query shape cannot be null");
    MS_CHECK_VALUE(
      query->GetShape().size() == 3 || query->GetShape().size() == 4,
      CheckAndConvertUtils::FormatCommMsg("For NsaSelectedAttentionInfer, the dim of query should be 3 or 4,",
                                          "but got shape ", ShapeVectorToStr(query->GetShape())));
  }
  if (!key->IsNone() && !key->IsDynamicRank()) {
    MS_CHECK_VALUE(!key->GetShape().empty(), "For NsaSelectedAttentionInfer, key shape cannot be null");
    MS_CHECK_VALUE(
      key->GetShape().size() == 3 || key->GetShape().size() == 4,
      CheckAndConvertUtils::FormatCommMsg("For NsaSelectedAttentionInfer, the dim of key should be 3 or 4,",
                                          "but got shape ", ShapeVectorToStr(key->GetShape())));
  }
  if (!value->IsNone() && !value->IsDynamicRank()) {
    MS_CHECK_VALUE(!value->GetShape().empty(), "For NsaSelectedAttentionInfer, value shape cannot be null");
    MS_CHECK_VALUE(
      value->GetShape().size() == 3 || value->GetShape().size() == 4,
      CheckAndConvertUtils::FormatCommMsg("For NsaSelectedAttentionInfer, the dim of value should be 3 or 4,",
                                          "but got shape ", ShapeVectorToStr(value->GetShape())));
  }

  auto layout_value =
    input_infos[kNsaSelectedAttentionInferInputLayoutOptionalIndex]->GetScalarValue<std::int64_t>().value();
  MS_CHECK_VALUE(layout_value == static_cast<int64_t>(FASInputLayoutMode::TND) ||
                   layout_value == static_cast<int64_t>(FASInputLayoutMode::BSND) ||
                   layout_value == static_cast<int64_t>(FASInputLayoutMode::BSH),
                 "For NsaSelectedAttentionInfer, layout support TND BSH BSND, but got " + std::to_string(layout_value));

  return OP_CHECK_SUCCESS;
}

ShapeArray NsaSelectedAttentionInferFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(primitive);
  if (input_infos[kNsaSelectedAttentionInferQueryIndex]->IsDynamicRank() ||
      input_infos[kNsaSelectedAttentionInferKeyIndex]->IsDynamicRank() ||
      input_infos[kNsaSelectedAttentionInferValueIndex]->IsDynamicRank()) {
    return {input_infos[kNsaSelectedAttentionInferQueryIndex]->GetShape()};
  }

  CheckValidation(primitive, input_infos);
  auto query_shape = input_infos[kNsaSelectedAttentionInferQueryIndex]->GetShape();
  auto key_shape = input_infos[kNsaSelectedAttentionInferKeyIndex]->GetShape();
  auto value_shape = input_infos[kNsaSelectedAttentionInferValueIndex]->GetShape();

  auto out_shape = query_shape;
  auto layout_value =
    input_infos[kNsaSelectedAttentionInferInputLayoutOptionalIndex]->GetScalarValue<std::int64_t>().value();
  if (layout_value == static_cast<int64_t>(FASInputLayoutMode::TND)) {
    out_shape[kIndex2] = HEAD_DIM_V_MAX;
  } else if (layout_value == static_cast<int64_t>(FASInputLayoutMode::BSND)) {
    out_shape[kIndex3] = value_shape[kIndex3];
  } else if (layout_value == static_cast<int64_t>(FASInputLayoutMode::BSH)) {
    MS_CHECK_VALUE((query_shape[kIndex2] % key_shape[kIndex2] == 0),
                   "The H of query shape should be divisible by key shape, but got query.shape is " +
                     ShapeVectorToStr(query_shape) + ", key.shape is " + ShapeVectorToStr(key_shape));
    out_shape[kIndex2] = value_shape[kIndex2] * (query_shape[kIndex2] / key_shape[kIndex2]);
  }
  return {out_shape};
}

std::vector<TypeId> NsaSelectedAttentionInferFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                 const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  const std::set<TypeId> qkv_valid_types = {kNumberTypeFloat16, kNumberTypeBFloat16};
  const std::set blocktable_valid_types = {kNumberTypeInt32};
  auto query_dtype = input_infos[kNsaSelectedAttentionInferQueryIndex]->GetType();
  auto key_dtype = input_infos[kNsaSelectedAttentionInferKeyIndex]->GetType();
  auto value_dtype = input_infos[kNsaSelectedAttentionInferValueIndex]->GetType();
  auto blocktable_dtype = input_infos[kNsaSelectedAttentionInferBlockTableOptionalIndex]->GetType();

  CheckAndConvertUtils::CheckTypeIdValid("query", query_dtype, qkv_valid_types, op_name);
  CheckAndConvertUtils::CheckTypeIdValid("key", key_dtype, qkv_valid_types, op_name);
  CheckAndConvertUtils::CheckTypeIdValid("value", value_dtype, qkv_valid_types, op_name);
  CheckAndConvertUtils::CheckTypeIdValid("block_table", blocktable_dtype, blocktable_valid_types, op_name);

  auto out_dtype = query_dtype;
  return {out_dtype};
}
}  // namespace ops
}  // namespace mindspore

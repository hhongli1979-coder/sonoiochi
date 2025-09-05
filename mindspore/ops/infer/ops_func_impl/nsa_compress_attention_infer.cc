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

#include "infer/ops_func_impl/nsa_compress_attention_infer.h"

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
int32_t NsaCompressAttentionInferFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                           const InferInfoPtrList &input_infos) const {
  auto &query = input_infos[kNsaCompressAttentionInferQueryIndex];
  auto &key = input_infos[kNsaCompressAttentionInferKeyIndex];
  auto &value = input_infos[kNsaCompressAttentionInferValueIndex];

  if (!query->IsNone() && !query->IsDynamicRank()) {
    MS_CHECK_VALUE(!query->GetShape().empty(), "For NsaCompressAttentionInfer, query shape cannot be null");
    MS_CHECK_VALUE(query->GetShape().size() == 3,
                   CheckAndConvertUtils::FormatCommMsg("For NsaCompressAttentionInfer, the dim of query should be 3,",
                                                       "but got shape ", ShapeVectorToStr(query->GetShape())));
  }
  if (!key->IsNone() && !key->IsDynamicRank()) {
    MS_CHECK_VALUE(!key->GetShape().empty(), "For NsaCompressAttentionInfer, key shape cannot be null");
    MS_CHECK_VALUE(key->GetShape().size() == 3,
                   CheckAndConvertUtils::FormatCommMsg("For NsaCompressAttentionInfer, the dim of key should be 3,",
                                                       "but got shape ", ShapeVectorToStr(key->GetShape())));
  }
  if (!value->IsNone() && !value->IsDynamicRank()) {
    MS_CHECK_VALUE(!value->GetShape().empty(), "For NsaCompressAttentionInfer, value shape cannot be null");
    MS_CHECK_VALUE(value->GetShape().size() == 3,
                   CheckAndConvertUtils::FormatCommMsg("For NsaCompressAttentionInfer, the dim of value should be 3,",
                                                       "but got shape ", ShapeVectorToStr(value->GetShape())));
  }

  auto layout_value =
    input_infos[kNsaCompressAttentionInferLayoutOptionalIndex]->GetScalarValue<std::int64_t>().value();
  MS_CHECK_VALUE(layout_value == static_cast<int64_t>(FASInputLayoutMode::TND),
                 "For NsaCompressAttentionInfer, layout only support TND, but got " + std::to_string(layout_value));

  return OP_CHECK_SUCCESS;
}

ShapeArray NsaCompressAttentionInferFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(primitive);
  if (input_infos[kNsaCompressAttentionInferQueryIndex]->IsDynamicRank() ||
      input_infos[kNsaCompressAttentionInferKeyIndex]->IsDynamicRank() ||
      input_infos[kNsaCompressAttentionInferValueIndex]->IsDynamicRank()) {
    return {input_infos[kNsaCompressAttentionInferQueryIndex]->GetShape(), input_infos[kNsaCompressAttentionInferQueryIndex]->GetShape()};
  }

  CheckValidation(primitive, input_infos);
  auto query_shape = input_infos[kNsaCompressAttentionInferQueryIndex]->GetShape();
  auto value_shape = input_infos[kNsaCompressAttentionInferValueIndex]->GetShape();
  auto out_shape = query_shape;
  auto topk_out_shape = query_shape;
  auto num_kv_heads = input_infos[kNsaCompressAttentionInferNumKeyValueHeadsIndex]->GetScalarValue<int64_t>().value();
  auto select_block_count =
    input_infos[kNsaCompressAttentionInferSelectBlockCountIndex]->GetScalarValue<int64_t>().value();
  auto layout_value =
    input_infos[kNsaCompressAttentionInferLayoutOptionalIndex]->GetScalarValue<std::int64_t>().value();
  if (layout_value == static_cast<int64_t>(FASInputLayoutMode::TND)) {
    out_shape[kIndex2] = value_shape[kIndex2] / num_kv_heads;
    topk_out_shape[kIndex1] = num_kv_heads;
    topk_out_shape[kIndex2] = select_block_count;
  } else if (layout_value == static_cast<int64_t>(FASInputLayoutMode::BSND)) {
    out_shape[kIndex3] = value_shape[kIndex2] / num_kv_heads;
    topk_out_shape[kIndex2] = num_kv_heads;
    topk_out_shape[kIndex3] = select_block_count;
  }
  return {out_shape, topk_out_shape};
}

std::vector<TypeId> NsaCompressAttentionInferFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                 const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto query_dtype = input_infos[kNsaCompressAttentionInferQueryIndex]->GetType();
  auto key_dtype = input_infos[kNsaCompressAttentionInferKeyIndex]->GetType();
  auto value_dtype = input_infos[kNsaCompressAttentionInferValueIndex]->GetType();
  auto blocktable_dtype = input_infos[kNsaCompressAttentionInferBlockTableOptionalIndex]->GetType();

  const std::set<TypeId> qkv_valid_types = {kNumberTypeFloat16, kNumberTypeBFloat16};
  const std::set blocktable_valid_types = {kNumberTypeInt32};
  CheckAndConvertUtils::CheckTypeIdValid("query", query_dtype, qkv_valid_types, op_name);
  CheckAndConvertUtils::CheckTypeIdValid("key", key_dtype, qkv_valid_types, op_name);
  CheckAndConvertUtils::CheckTypeIdValid("value", value_dtype, qkv_valid_types, op_name);
  CheckAndConvertUtils::CheckTypeIdValid("block_table", blocktable_dtype, blocktable_valid_types, op_name);

  auto out_dtype = query_dtype;
  auto topk_out_dtype = kNumberTypeFloat32;
  return {out_dtype, topk_out_dtype};
}
}  // namespace ops
}  // namespace mindspore

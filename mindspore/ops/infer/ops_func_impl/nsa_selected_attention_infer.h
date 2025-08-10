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

#ifndef MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_NSA_SELECTED_ATTENTION_INFER_H_
#define MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_NSA_SELECTED_ATTENTION_INFER_H_

#include <memory>
#include <vector>
#include "mindapi/base/types.h"
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore {
namespace ops {
constexpr size_t HEAD_DIM_V_MAX = 128;
class NsaSelectedAttentionInferFuncImpl : public OpFuncImpl {
 public:
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  int32_t CheckValidation(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override;
  bool GeneralInferRegistered() const override { return true; };

  enum NsaSelectedAttentionInferInputIndex : size_t {
    kNsaSelectedAttentionInferQueryIndex = 0,
    kNsaSelectedAttentionInferKeyIndex = 1,
    kNsaSelectedAttentionInferValueIndex = 2,
    kNsaSelectedAttentionInferTopkIndicesIndex = 3,
    kNsaSelectedAttentionInferAttenMaskIndex = 4,
    kNsaSelectedAttentionInferBlockTableOptionalIndex = 5,
    kNsaSelectedAttentionInferActualQSeqLenOptionalIndex = 6,
    kNsaSelectedAttentionInferActualSelKvSeqLenOptionalIndex = 7,
    kNsaSelectedAttentionInferInputLayoutOptionalIndex = 8,
    kNsaSelectedAttentionInferNumHeadsIndex = 9,
    kNsaSelectedAttentionInferNumKeyValueHeadsIndex = 10,
    kNsaSelectedAttentionInferSelectBlockSizeIndex = 11,
    kNsaSelectedAttentionInferSelectBlockCountIndex = 12,
    kNsaSelectedAttentionInferPageBlockSizeIndex = 13,
    kNsaSelectedAttentionInferScaleValueIndex = 14,
    kNsaSelectedAttentionInferSparseModeIndex = 15,
    kNsaSelectedAttentionInferInputsNum = 16
  };
  enum NsaSelectedAttentionInferOutputIndex : size_t {
    kNsaSelectedAttentionInferOutput = 0,
    kNsaSelectedAttentionInferOutputsNum = 1
  };
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_NSA_SELECTED_ATTENTION_INFER_H_

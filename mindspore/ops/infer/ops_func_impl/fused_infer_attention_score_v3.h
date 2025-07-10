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

#ifndef MINDSPORE_CORE_OPS_FUNC_IMPL_FUSED_INFER_ATTENTION_SCORE_V3_H_
#define MINDSPORE_CORE_OPS_FUNC_IMPL_FUSED_INFER_ATTENTION_SCORE_V3_H_
#include <vector>
#include <set>
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore {
namespace ops {
enum FusedInferAttentionScoreV3InputIndex : size_t {
  kFusedInferAttentionScoreV3InputQueryIndex = 0,
  kFusedInferAttentionScoreV3InputKeyIndex,
  kFusedInferAttentionScoreV3InputValueIndex,
  kFusedInferAttentionScoreV3InputPseShiftIndex,
  kFusedInferAttentionScoreV3InputAttnMaskIndex,
  kFusedInferAttentionScoreV3InputActualSeqLengthsIndex,
  kFusedInferAttentionScoreV3InputActualSeqLengthsKvIndex,
  kFusedInferAttentionScoreV3InputDequantScale1Index,
  kFusedInferAttentionScoreV3InputQuantScale1Index,
  kFusedInferAttentionScoreV3InputDequantScale2Index,
  kFusedInferAttentionScoreV3InputQuantScale2Index,
  kFusedInferAttentionScoreV3InputQuantOffset2Index,
  kFusedInferAttentionScoreV3InputAntiquantScaleIndex,
  kFusedInferAttentionScoreV3InputAntiquantOffsetIndex,
  kFusedInferAttentionScoreV3InputBlockTableIndex,
  kFusedInferAttentionScoreV3InputQueryPaddingSizeIndex,
  kFusedInferAttentionScoreV3InputKvPaddingSizeIndex,
  kFusedInferAttentionScoreV3InputKeyAntiquantScaleIndex,
  kFusedInferAttentionScoreV3InputKeyAntiquantOffsetIndex,
  kFusedInferAttentionScoreV3InputValueAntiquantScaleIndex,
  kFusedInferAttentionScoreV3InputValueAntiquantOffsetIndex,
  kFusedInferAttentionScoreV3InputKeySharedPrefixIndex,
  kFusedInferAttentionScoreV3InputValueSharedPrefixIndex,
  kFusedInferAttentionScoreV3InputActualSharedPrefixLenIndex,
  kFusedInferAttentionScoreV3InputQueryRopeIndex,
  kFusedInferAttentionScoreV3InputKeyRopeIndex,
  kFusedInferAttentionScoreV3InputKeyRopeAntiquantScaleIndex,
  // attrs
  kFusedInferAttentionScoreV3InputNumHeadsIndex,
  kFusedInferAttentionScoreV3InputScaleIndex,
  kFusedInferAttentionScoreV3InputPreTokensIndex,
  kFusedInferAttentionScoreV3InputNextTokensIndex,
  kFusedInferAttentionScoreV3InputLayoutIndex,
  kFusedInferAttentionScoreV3InputNumKeyValueHeadsIndex,
  kFusedInferAttentionScoreV3InputSparseModeIndex,
  kFusedInferAttentionScoreV3InputInnerPreciseIndex,
  kFusedInferAttentionScoreV3InputBlockSizeIndex,
  kFusedInferAttentionScoreV3InputAntiquantModeIndex,
  kFusedInferAttentionScoreV3InputSoftmaxLseFlagIndex,
  kFusedInferAttentionScoreV3InputKeyAntiquantModeIndex,
  kFusedInferAttentionScoreV3InputValueAntiquantModeIndex,
  kFusedInferAttentionScoreV3InputsNum,
};
enum FusedInferAttentionScoreV3OutputIndex : size_t {
  kFusedInferAttentionScoreV3OutputAttentionOutIndex = 0,
  kFusedInferAttentionScoreV3OutputSoftmaxLseIndex,
  kFusedInferAttentionScoreV3OutputsNum,
};

class OPS_API FusedInferAttentionScoreV3FuncImpl : public OpFuncImpl {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
  std::set<int64_t> GetValueDependArgIndices() const override;
};
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_FUNC_IMPL_FUSED_INFER_ATTENTION_SCORE_V3_H_

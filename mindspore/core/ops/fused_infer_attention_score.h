/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_FUSED_INFER_ATTENTION_SCORE_H_
#define MINDSPORE_CORE_OPS_FUSED_INFER_ATTENTION_SCORE_H_
#include <map>
#include <memory>
#include <vector>
#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
constexpr auto kNameFusedInferAttentionScore = "FusedInferAttentionScore";
enum FusedInferAttentionScoreInputIndex : size_t {
  kFusedInferAttentionScoreInputQueryIndex = 0,
  kFusedInferAttentionScoreInputKeyIndex,
  kFusedInferAttentionScoreInputValueIndex,
  kFusedInferAttentionScoreInputPseShiftIndex,
  kFusedInferAttentionScoreInputAttnMaskIndex,
  kFusedInferAttentionScoreInputActualSeqLengthsIndex,
  kFusedInferAttentionScoreInputActualSeqLengthsKvIndex,
  kFusedInferAttentionScoreInputDequantScale1Index,
  kFusedInferAttentionScoreInputQuantScale1Index,
  kFusedInferAttentionScoreInputDequantScale2Index,
  kFusedInferAttentionScoreInputQuantScale2Index,
  kFusedInferAttentionScoreInputQuantOffset2Index,
  kFusedInferAttentionScoreInputAntiquantScaleIndex,
  kFusedInferAttentionScoreInputAntiquantOffsetIndex,
  kFusedInferAttentionScoreInputBlockTableIndex,
  kFusedInferAttentionScoreInputsNum,
};
enum FusedInferAttentionScoreOutputIndex : size_t {
  kFusedInferAttentionScoreOutputAttentionOutIndex = 0,
  kFusedInferAttentionScoreOutputsNum,
};

/// \brief FusedInferAttentionScore.
/// Refer to Python API @ref mindspore.ops.FusedInferAttentionScore for more details.
class MIND_API FusedInferAttentionScore : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(FusedInferAttentionScore);
  /// \brief Constructor.
  FusedInferAttentionScore() : BaseOperator(kNameFusedInferAttentionScore) {
    InitIOName({"query", "key", "value", "pse_shift", "attn_mask", "actual_seq_lengths", "actual_seq_lengths_kv",
                "dequant_scale1", "quant_scale1", "dequant_scale2", "quant_scale2", "quant_offset2", "antiquant_scale",
                "antiquant_offset", "block_table"},
               {"attention_out"});
  }
};
AbstractBasePtr FusedInferAttentionScoreInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args);
using FusedInferAttentionScorePtr = std::shared_ptr<FusedInferAttentionScore>;
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_FUSED_INFER_ATTENTION_SCORE_H_

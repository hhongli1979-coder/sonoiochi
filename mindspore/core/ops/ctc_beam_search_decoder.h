/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_CTC_BEAM_SEARCH_DECODER_H_
#define MINDSPORE_CORE_OPS_CTC_BEAM_SEARCH_DECODER_H_
#include <memory>
#include <vector>

#include <memory>
#include <vector>
#include "mindapi/base/types.h"
#include "ops/base_operator.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCTCBeamSearchDecoder = "CTCBeamSearchDecoder";
/// \brief Performs beam search decoding on the logits given in input.
/// Refer to Python API @ref mindspore.ops.CTCBeamSearchDecoder for more details.
class MIND_API CTCBeamSearchDecoder : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(CTCBeamSearchDecoder);
  /// \brief Constructor.
  CTCBeamSearchDecoder() : BaseOperator(kNameCTCBeamSearchDecoder) {
    InitIOName({"inputs", "sequence_length"},
               {"decoded_indices", "decoded_values", "decoded_shape", "log_probability"});
  }
};
abstract::AbstractBasePtr CTCBeamSearchDecoderInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                    const std::vector<abstract::AbstractBasePtr> &input_args);

using PrimCTCBeamSearchDecoderPtr = std::shared_ptr<CTCBeamSearchDecoder>;
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_CTC_BEAM_SEARCH_DECODER_H_

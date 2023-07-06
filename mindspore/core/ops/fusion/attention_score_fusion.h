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

#ifndef MINDSPORE_CORE_OPS_ATTENTION_SCORE_FUSION_H_
#define MINDSPORE_CORE_OPS_ATTENTION_SCORE_FUSION_H_
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore::ops {
constexpr auto kNameAttentionScoreFusion = "AttentionScoreFusion";
/// \brief Define AttentionScoreFusion operator prototype.
class MIND_API AttentionScoreFusion : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(AttentionScoreFusion);
  /// \brief Constructor.
  AttentionScoreFusion() : BaseOperator(kNameAttentionScoreFusion) { InitIOName({"input, weight, bias"}, {"output"}); }

  /// \brief Method to init the op's attributes.
  ///
  /// \param[in] keep_dims Define a boolean value to indicate the dimension of output is equal to that of input or not.
  void Init(bool keep_dims);

  // /// \brief Method to set keep_dims attribute.
  // ///
  // /// \param[in] keep_dims Define a boolean value to indicate the dimension of output is equal to that of input or
  // not. void set_keep_dims(const bool keep_dims);

  // /// \brief Method to get keep_dims attribute.
  // ///
  // /// \return a boolean value to indicate the dimension of output is equal to that of input or not.
  // bool get_keep_dims() const;
};
abstract::AbstractBasePtr AttentionScoreFusionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                    const std::vector<abstract::AbstractBasePtr> &input_args);
using PrimAttentionScoreFusion = std::shared_ptr<AttentionScoreFusion>;
}  // namespace mindspore::ops

#endif

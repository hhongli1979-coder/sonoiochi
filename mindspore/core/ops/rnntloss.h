/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_RNNTLOSS_H_
#define MINDSPORE_CORE_OPS_RNNTLOSS_H_

#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameRNNTLoss = "RNNTLoss";
/// \brief RNNTLoss operation. Refer to Python API @ref mindspore.ops.RNNTLoss for more details.
class MIND_API RNNTLoss : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(RNNTLoss);
  /// \brief Constructor.
  RNNTLoss() : BaseOperator(kNameRNNTLoss) {
    InitIOName({"acts", "label", "input_lengths", "label_lengths"}, {"costs", "grads"});
  }
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.RNNTLoss for the inputs.
  void Init(const int64_t blank_label = 0);
  /// \brief Set blank_label.
  void set_blank_label(const std::vector<int64_t> &blank_label);
  /// \brief Get blank_label.
  ///
  /// \return blank_label.
  std::vector<int64_t> get_blank_label() const;
};

abstract::AbstractBasePtr RNNTLossInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_RNNTLOSS_H_

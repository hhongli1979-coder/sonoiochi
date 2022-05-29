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

#ifndef MINDSPORE_CORE_OPS_MULTILABEL_MARGIN_LOSS_GRAD_H_
#define MINDSPORE_CORE_OPS_MULTILABEL_MARGIN_LOSS_GRAD_H_
#include <memory>
#include <map>
#include <vector>
#include <set>
#include <string>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
#include "ops/base_operator.h"
#include "mindapi/base/types.h"
#include "mindspore/core/ops/core_ops.h"

namespace mindspore {
namespace ops {
constexpr auto kNameMultilabelMarginLossGrad = "MultilabelMarginLossGrad";
/// \brief Creates the grad of a criterion that optimizes a multi-class multi-classification hinge loss.
/// Refer to Python API @ref mindspore.ops.MultilabelMarginLossGrad for more details.
class MIND_API MultilabelMarginLossGrad : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(MultilabelMarginLossGrad);
  /// \brief Constructor.
  MultilabelMarginLossGrad() : BaseOperator(kNameMultilabelMarginLossGrad) {
    InitIOName({"y_grad", "x", "target", "is_target"}, {"x_grad"});
  }

  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.MultilabelMarginLossGrad for the inputs.
  void Init() const {}
  /// \brief Get reduction.
  int64_t get_reduction() const;
};

AbstractBasePtr MultilabelMarginLossGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                              const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_MULTILABEL_MARGIN_LOSS_GRAD_H_

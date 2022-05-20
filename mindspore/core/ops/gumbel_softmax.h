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

#ifndef MINDSPORE_CORE_OPS_GUMBEL_SOFTMAX_H_
#define MINDSPORE_CORE_OPS_GUMBEL_SOFTMAX_H_

#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameGumbelSoftmax = "GumbelSoftmax";
/// \brief GumbelSoftmax operation. Refer to Python API @ref mindspore.ops.GumbelSoftmax for more details.
class MIND_API GumbelSoftmax : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(GumbelSoftmax);
  /// \brief Constructor.
  GumbelSoftmax() : BaseOperator(kNameGumbelSoftmax) { InitIOName({"logits"}, {"y"}); }
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.Softmax for the inputs.
  void Init(const float tau = 1, const bool hard = false, const int64_t dim = -1);
  /// \brief Set axis.
  void set_tau(const float &tau);
  void set_hard(const bool &hard);
  void set_dim(const int64_t &dim);
  /// \brief Get axis.
  ///
  /// \return axis.
  float get_tau() const;
  bool get_hard() const;
  int64_t get_dim() const;
};

abstract::AbstractBasePtr GumbelSoftmaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                             const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_GUMBEL_SOFTMAX_H_

/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_FUSED_OVERFLOW_H_
#define MINDSPORE_CORE_OPS_FUSED_OVERFLOW_H_

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "mindapi/base/types.h"
#include "ops/base_operator.h"

namespace mindspore {
namespace ops {
constexpr auto kNameFusedOverflow = "FusedOverflow";
/// \brief Inner operation FusedOverflow.
class MIND_API FusedOverflow : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(FusedOverflow);
  /// \brief Constructor.
  FusedOverflow() : BaseOperator(kNameFusedOverflow) { InitIOName({"x"}, {"cond"}); }
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.FusedOverflow for the inputs.
  void Init() {}
};

MIND_API abstract::AbstractBasePtr FusedOverflowInfer(const abstract::AnalysisEnginePtr &,
                                                      const PrimitivePtr &primitive,
                                                      const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_FUSED_OVERFLOW_H_

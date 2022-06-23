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

#ifndef MINDSPORE_CORE_OPS_PAD_V2_H_
#define MINDSPORE_CORE_OPS_PAD_V2_H_
#include <vector>
#include <string>
#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNamePadV2 = "PadV2";
/// \brief Pads the input tensor according to the paddings.
/// Refer to Python API @ref mindspore.ops.PadV2 for more details.
class MIND_API PadV2 : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(PadV2);
  /// \brief Constructor.
  PadV2() : BaseOperator(kNamePadV2) { InitIOName({"input_x", "paddings"}, {"y"}); }
  explicit PadV2(const std::string k_name) : BaseOperator(k_name) { InitIOName({"input_x", "paddings"}, {"y"}); }
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.PadV2 for the inputs.
  void Init() const {}
};
abstract::AbstractBasePtr PadV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                     const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_PAD_V2_H_

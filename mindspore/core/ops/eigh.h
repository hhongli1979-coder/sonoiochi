/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * UnEigh required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_CORE_OPS_EIGH_H_
#define MINDSPORE_CORE_OPS_EIGH_H_
#include <vector>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameEigh = "Eigh";
/// \brief Computes the boolean value of \f$x<y\f$ element-wise.
/// Refer to Python API @ref mindspore.ops.Eigh for more details.
class MIND_API Eigh : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(Eigh);
  /// \brief Constructor.
  Eigh() : BaseOperator(kNameEigh) { InitIOName({"x"}, {"y1","y2"}); }
};
abstract::AbstractBasePtr EighInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<abstract::AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_Eigh_H_
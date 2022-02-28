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

#ifndef MINDSPORE_CORE_OPS_IGAMMAC_H
#define MINDSPORE_CORE_OPS_IGAMMAC_H

#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
constexpr auto kNameIgammac = "Igammac";
/// \brief Compute the upper regularized incomplete Gamma function Q(a, x).
/// Refer to Python API @ref mindspore.ops.Igamma for more details.
class MS_CORE_API Igammac : public PrimitiveC {
 public:
  /// \brief Constructor.
  Igammac() : PrimitiveC(kNameIgammac) { InitIOName({"a", "x"}, {"z"}); }
  /// \brief Destructor.
  ~Igammac() = default;
  MS_DECLARE_PARENT(Igammac, PrimitiveC);
};

AbstractBasePtr IgammacInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_IGAMMAC_H

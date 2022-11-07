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
 
/* #ifndef MINDSPORE_CORE_OPS_FMIN_H_
#define MINDSPORE_CORE_OPS_FMIN_H_
#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameFmin = "Fmin";
class MIND_API Fmin : public BaseOperator {
 public:
  Fmin() : BaseOperator(kNameFmin) { InitIOName({"x1", "x2"}, {"y"}); }

 // ~Fmin() = default;
  
  MIND_API_BASE_MEMBER(Fmin);
  void Init() const {}
};
abstract::AbstractBasePtr FminInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                     const std::vector<abstract::AbstractBasePtr> &input_args);
using PrimFminPtr = std::shared_ptr<Fmin>;
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_FMIN_H_ */

#ifndef MINDSPORE_CORE_OPS_FMIN_H_
#define MINDSPORE_CORE_OPS_FMIN_H_
#include <map>
#include <vector>
#include <string>
#include <memory>

#include "ops/base_operator.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace ops {
constexpr auto kNameFmin = "Fmin";
/// \brief Computes the minimum of input tensors element-wise.
/// Refer to Python API @ref mindspore.ops.Minimum for more details.
class MIND_API Fmin : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(Fmin);
  /// \brief Constructor.
  Fmin() : BaseOperator(kNameFmin) { InitIOName({"x", "y"}, {"output"}); }
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.Minimum for the inputs.
  void Init() const {}
};
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_FMIN_H_

/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_EXPM1_H_
#define MINDSPORE_CORE_OPS_EXPM1_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameExpm1 = "Expm1";
/// \brief Returns exponential of a tensor element-wise.
/// Refer to Python API @ref mindspore.ops.ExpM1 for more details.
class MS_CORE_API Expm1 : public PrimitiveC {
 public:
  /// \brief Constructor.
  Expm1() : PrimitiveC(prim::kPrimExpm1->name()) { InitIOName({"x"}, {"y"}); }
  /// \brief Destructor.
  ~Expm1() = default;
  MS_DECLARE_PARENT(Expm1, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.Expm1 for the inputs.
  void Init() {}
};
AbstractBasePtr Expm1Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_EXPM1_H_
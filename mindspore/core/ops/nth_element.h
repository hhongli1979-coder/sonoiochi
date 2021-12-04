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


#ifndef MINDSPORE_CORE_OPS_NTH_ELEMENT_H_
#define MINDSPORE_CORE_OPS_NTH_ELEMENT_H_
#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameNthElement = "NthElement";
/// \brief Finds values of the n-th order statistic for the last dimension.
/// Refer to Python API @ref mindspore.ops.NthElement for more details.
class MS_CORE_API NthElement : public PrimitiveC {
 public:
  /// \brief Constructor.
  NthElement() : PrimitiveC(kNameNthElement) {InitIOName({"input", "n"}, {"output"});}
  /// \brief Destructor.
  ~NthElement() = default;
  MS_DECLARE_PARENT(NthElement, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.NthElement for the inputs.
  void Init() {}
};
AbstractBasePtr NthElementInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_FLATTEN_H_
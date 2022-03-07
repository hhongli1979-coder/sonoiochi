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

#ifndef MINDSPORE_CORE_OPS_EYE_H_
#define MINDSPORE_CORE_OPS_EYE_H_
#include <vector>
#include <memory>
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameEye = "Eye";
/// \brief Returns a Tensor whose value is evenly spaced in the interval start and end (including start and end).
/// Refer to Python API @ref mindspore.ops.Eye for more details.
class MS_CORE_API Eye : public PrimitiveC {
 public:
  /// \brief Constructor.
  Eye() : PrimitiveC(kNameEye) { InitIOName({"num_rows", "num_columns", "t"}, {"y"}); }
  /// \brief Destructor.
  ~Eye() = default;
  MS_DECLARE_PARENT(Eye, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.Ones for the inputs.
  void Init() {}
};

AbstractBasePtr EyeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args);
using PrimEyePtr = std::shared_ptr<Eye>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_EYE_H_

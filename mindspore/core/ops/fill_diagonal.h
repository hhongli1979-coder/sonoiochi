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

#ifndef MINDSPORE_CORE_OPS_FILL_DIAGONAL_H_
#define MINDSPORE_CORE_OPS_FILL_DIAGONAL_H_

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameFillDiagonal = "FillDiagonal";
/// \brief Fill the main diagonal of a tensor that has at least 2-dimensions.
/// Refer to Python API @ref mindspore.ops.FillDiagonal for more details.
class FillDiagonal : public PrimitiveC {
 public:
  /// \brief Constructor.
  FillDiagonal() : PrimitiveC(kNameFillDiagonal) { InitIOName({"input_x"}, {"y"}); }
  /// \brief Destructor.
  ~FillDiagonal() = default;
  MS_DECLARE_PARENT(FillDiagonal, PrimitiveC);
};

AbstractBasePtr FillDiagonalInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args);

using PrimFillDiagonalPtr = std::shared_ptr<FillDiagonal>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_FILL_DIAGONAL_H_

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

#ifndef MINDSPORE_CORE_OPS_AFFINE_GRID_H_
#define MINDSPORE_CORE_OPS_AFFINE_GRID_H_
#include <vector>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameAffineGrid = "AffineGrid";
/// \brief Returns a Tensor whose value is evenly spaced in the interval theta and output_size (including
/// align_corners). Refer to Python API @ref mindspore.ops.AffineGrid for more details.
class MS_CORE_API AffineGrid : public PrimitiveC {
 public:
  /// \brief Constructor.
  AffineGrid() : PrimitiveC(kNameAffineGrid) { InitIOName({"theta", "output_size"}, {"y"}); }
  /// \brief Destructor.
  ~AffineGrid() = default;
  MS_DECLARE_PARENT(AffineGrid, PrimitiveC);
  /// \brief Init. Refer to the parameters of Python API @ref mindspore.ops.Ones for the inputs.
  void Init() {}
};
AbstractBasePtr AffineGridInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args);
using PrimAffineGridPtr = std::shared_ptr<AffineGrid>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_AFFINE_GRID_H_

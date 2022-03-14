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

#ifndef MINDSPORE_CORE_OPS_GRAD_GRID_SAMPLER_2D_GRAD_H_
#define MINDSPORE_CORE_OPS_GRAD_GRID_SAMPLER_2D_GRAD_H_
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameGridSampler2DGrad = "GridSampler2DGrad";
class GridSampler2DGrad : public PrimitiveC {
 public:
  GridSampler2DGrad() : PrimitiveC(kNameGridSampler2DGrad) { InitIOName({"grad", "input_x", "grid"}, {"dx", "dgrid"}); }
  ~GridSampler2DGrad() = default;
  MS_DECLARE_PARENT(GridSampler2DGrad, PrimitiveC);
};
AbstractBasePtr GridSampler2DGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args);
using PrimGridSampler2DGrad = std::shared_ptr<GridSampler2DGrad>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_GRAD_GRID_SAMPLER_2D_GRAD_H_

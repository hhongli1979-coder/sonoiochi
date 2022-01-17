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

#ifndef MINDSPORE_CORE_OPS_AdaptiveAvgPool3dGrad_H_
#define MINDSPORE_CORE_OPS_AdaptiveAvgPool3dGrad_H_
#include <memory>
#include <vector>
#include "abstract/abstract_value.h"
#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameAdaptiveAvgPool3dGrad = "AdaptiveAvgPool3dGrad";
class AdaptiveAvgPool3dGrad : public PrimitiveC {
 public:
  AdaptiveAvgPool3dGrad() : PrimitiveC(kNameAdaptiveAvgPool3dGrad) {
    InitIOName({"input_grad", "orig_input_shape"}, {"output_grad"});
  }
  ~AdaptiveAvgPool3dGrad() = default;
  MS_DECLARE_PARENT(AdaptiveAvgPool3dGrad, PrimitiveC);
};

AbstractBasePtr AdaptiveAvgPool3dGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args);
using PrimAdaptiveAvgPool3dGradPtr = std::shared_ptr<AdaptiveAvgPool3dGrad>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_AdaptiveAvgPool3dGrad_H_

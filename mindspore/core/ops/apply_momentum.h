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

#ifndef MINDSPORE_CORE_OPS_APPLY_CENTERED_RMS_PROP_H_
#define MINDSPORE_CORE_OPS_APPLY_CENTERED_RMS_PROP_H_
#include <vector>
#include <memory>
#include <string>
#include <set>
#include <map>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameApplyMomentum = "kNameApplyMomentum";
class ApplyCenteredRMSProp : public PrimitiveC {
 public:
  ApplyMomentum() : PrimitiveC(kNameApplyMomentum) {
    InitIOName(
      {"var", "accum", "lr", "grad", "momentum"},
      {"var", "accum"});
  }
  ~ApplyMomentum() = default;
  MS_DECLARE_PARENT(ApplyMomentum, PrimitiveC);
};
AbstractBasePtr ApplyMomentumInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args);
using PrimApplyMomentumPtr = std::shared_ptr<ApplyMomentum>;
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_ApplyMomentum_H_

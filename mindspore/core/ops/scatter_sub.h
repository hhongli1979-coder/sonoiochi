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

#ifndef MINSPORE_CORE_OPS_SCATTER_SUB_H_
#define MINSPORE_CORE_OPS_SCATTER_SUB_H_
#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameScatterSub = "ScatterSub";
class MS_CORE_API ScatterSub : public PrimitiveC {
 public:
  ScatterSub() : PrimitiveC(kNameScatterSub) { InitIOName({"input_x", "indices", "updates"}, {"y"}); }
  ~ScatterSub() = default;
  MS_DECLARE_PARENT(ScatterSub, PrimitiveC);
};
AbstractBasePtr ScatterSubInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args);
using kPrimScatterSubPtr = std::shared_ptr<ScatterSub>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINSPORE_CORE_OPS_SCATTER_SUB_H_

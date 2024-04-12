/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "backend/common/expander/fallback/fallback_irbuilder.h"
#include "include/common/utils/utils.h"
#include "utils/shape_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace expander {
REG_FALLBACK_BUILDER("OneHotExt").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex0);
  auto depth = ib->GetInput(kIndex1);
  auto on_value = ib->GetInput(kIndex2);
  auto off_value = ib->GetInput(kIndex3);
  auto axis = ib->Value<int64_t>(-1);
  auto depth_opt = ops::GetScalarValue<int64_t>(depth->BuildValue());
  if (depth_opt.value() == -1) {
    auto max_depth = ib->Emit("Max", {x});
    auto max_depth_add = ib->Add(ib->Tensor(1, x->dtype()), max_depth);
    auto new_depth = ib->Maximum(ib->Tensor(1, x->dtype()), max_depth_add);
    auto out = ib->Emit("OneHot", {x, new_depth, on_value, off_value, axis});
    return {out};
  }
  auto out = ib->Emit("OneHot", {x, depth, on_value, off_value, axis});
  return {out};
});
}  // namespace expander
}  // namespace mindspore

/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "frontend/operator/infer/primitive_infer_map.h"
#include <string>
#include <vector>
#include <set>
#include "abstract/abstract_function.h"
#include "abstract/ops/infer_functions.h"
#include "frontend/operator/infer/ops_front_infer_function.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace frontend::infer {
using abstract::PrimitiveEvalImplMap;
using abstract::StandardPrimitiveImplReg;
PrimitiveEvalImplMap *GetPrimitiveEvalMap() {
  using R = PrimitiveEvalImplMap::mapped_type;
  static PrimitiveEvalImplMap frontend_prim_eval_implement_map = {
    // Set impl to null as it will use PartialEvaluator;
    {prim::kPrimPartial, R{nullptr, nullptr, true}},
    {prim::kPrimFusedPushWeight, R{nullptr, nullptr, true}},
    {prim::kPrimFusedPullWeight, R{nullptr, nullptr, true}},
  };
  return &frontend_prim_eval_implement_map;
}

StandardPrimitiveImplReg GetUniformPrimitiveInferImpl(const PrimitivePtr &primitive) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto iter = GetPrimitiveEvalMap()->find(primitive);
  if (iter != GetPrimitiveEvalMap()->end()) {
    return iter->second;
  }
  iter = abstract::GetDeprecatedPrimitiveEvalMap()->find(primitive);
  if (iter != abstract::GetDeprecatedPrimitiveEvalMap()->end()) {
    return iter->second;
  }
  iter = abstract::GetPrimitiveEvalMap()->find(primitive);
  if (iter != abstract::GetPrimitiveEvalMap()->end()) {
    return iter->second;
  }
  return StandardPrimitiveImplReg();
}
}  // namespace frontend::infer
}  // namespace mindspore

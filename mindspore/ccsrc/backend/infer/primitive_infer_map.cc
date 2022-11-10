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

#include "backend/infer/primitive_infer_map.h"
#include <string>
#include <vector>
#include <set>
#include "abstract/abstract_function.h"
#include "abstract/ops/infer_functions.h"
#include "utils/ms_context.h"
#include "backend/infer/infer_functions.h"
namespace mindspore {
namespace backend::infer {
using abstract::InferAbstractImpl;
using abstract::InferValueImpl;
using abstract::OpInferBasePtr;

PrimitiveEvalImplMap *GetPrimitiveEvalMap() {
  static PrimitiveEvalImplMap prim_backend_eval_implement_map;
  return &prim_backend_eval_implement_map;
}
StandardPrimitiveImplReg GetUniformPrimitiveInferImpl(const PrimitivePtr &primitive) {
  auto iter = GetPrimitiveEvalMap()->find(primitive);
  if (iter != GetPrimitiveEvalMap()->end()) {
    return iter->second;
  }
  iter = abstract::GetPrimitiveEvalMap()->find(primitive);
  if (iter != abstract::GetPrimitiveEvalMap()->end()) {
    return iter->second;
  }
  iter = abstract::GetDeprecatedPrimitiveEvalMap()->find(primitive);
  if (iter != abstract::GetPrimitiveEvalMap()->end()) {
    return iter->second;
  }
  return StandardPrimitiveImplReg();
}
}  // namespace backend::infer
}  // namespace mindspore

/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_INFER_PRIMITIVE_INFER_MAP_H_
#define MINDSPORE_CCSRC_BACKEND_INFER_PRIMITIVE_INFER_MAP_H_

#include <vector>
#include <set>
#include <string>
#include <memory>
#include "utils/hash_map.h"
#include "ir/primitive.h"
#include "ops/primitive_c.h"
#include "mindspore/core/ops/core_ops.h"
#include "abstract/abstract_value.h"
#include "ir/anf.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "include/backend/visible.h"
namespace mindspore {
namespace backend::infer {
using abstract::PrimitiveEvalImplMap;
using abstract::StandardPrimitiveImplReg;

PrimitiveEvalImplMap *GetPrimitiveEvalMap();
// GetUniformPrimitiveInferImpl will get infer function from:
// 1. backend::GetPrimitiveEvalMap
// 2. abstract::GetPrimitiveEvalMap
// 3. abstract::GetDeprecatedPrimitiveEvalMap
BACKEND_EXPORT StandardPrimitiveImplReg GetUniformPrimitiveInferImpl(const PrimitivePtr &primitive);
#define REGISTER_PRIMITIVE_BACKEND_EVAL_IMPL(name, primitive, infer_impl, infer_value_impl)                            \
  auto helper_##name = abstract::RegisterStandardPrimitiveEvalHelper(backend::infer::GetPrimitiveEvalMap(), primitive, \
                                                                     infer_impl, infer_value_impl, true);
}  // namespace backend::infer
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_INFER_PRIMITIVE_INFER_MAP_H_

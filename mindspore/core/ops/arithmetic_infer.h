/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_ARITHMETIC_INFER_H_
#define MINDSPORE_CORE_OPS_ARITHMETIC_INFER_H_

#include <vector>
#include <set>
#include "abstract/dshape.h"
#include "ir/anf.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
abstract::ShapePtr ArithmeticInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);

TypePtr ArithmeticInferType(const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &input_args,
                            const std::set<TypePtr> &valid_types);

TypePtr ArithmeticFusionInferType(const PrimitivePtr &primitive,
                                  const std::vector<abstract::AbstractBasePtr> &input_args,
                                  const std::set<TypePtr> &valid_types);
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_ARITHMETIC_INFER_H_

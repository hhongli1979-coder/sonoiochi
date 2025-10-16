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

#include <map>
#include <string>
#include "infer/ops_func_impl/mul.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"

namespace mindspore::ops {
ShapeArray MulFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  const auto &x_shape = input_infos[kInputIndex0]->GetShape();
  const auto &y_shape = input_infos[kInputIndex1]->GetShape();
  auto output_shape = CalBroadCastShape(x_shape, y_shape, primitive->name());
  return {output_shape};
}

std::vector<TypeId> MulFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  const auto &x_type = input_infos[kInputIndex0]->GetType();
  const auto &y_type = input_infos[kInputIndex1]->GetType();
  if (x_type != y_type) {
    return {PromoteType(x_type, y_type, primitive->name())};
  }
  return {x_type};
}
}  // namespace mindspore::ops

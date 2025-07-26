/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include <set>
#include <memory>
#include <algorithm>

#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"
#include "infer/ops_func_impl/fused_deep_moe.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kX = 0;
}  // namespace

ShapeArray FusedDeepMoeFuncImpl::InferShape(const PrimitivePtr &primitive,
                                            const InferInfoPtrList &input_infos) const {
  // Get input tensor shape.
  auto &x_info = input_infos[kX];
  const auto &x_shape = x_info->GetShape();

  return {x_shape};
}

TypeIdList FusedDeepMoeFuncImpl::InferType(const PrimitivePtr &primitive,
                                           const InferInfoPtrList &input_infos) const {
  auto op_name = primitive->name();
  const std::set<TypeId> x_valid_types = {kNumberTypeFloat16, kNumberTypeBFloat16};
  auto x_type = input_infos[kX]->GetType();
  CheckType(x_valid_types, x_type, op_name, "x");

  return {x_type};
}
}  // namespace ops
}  // namespace mindspore

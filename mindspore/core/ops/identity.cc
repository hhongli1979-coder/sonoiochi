/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <vector>
#include <memory>
#include "ops/identity.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
AbstractBasePtr IdentityInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto identity_prim = primitive->cast<PrimIdentityPtr>();
  MS_EXCEPTION_IF_NULL(identity_prim);
  auto prim_name = identity_prim->name();

  // Infer type
  auto x_type = input_args[0]->BuildType()->cast<TensorTypePtr>()->element();
  std::set<TypePtr> valid_x_type = {TypeIdToType(kObjectTypeTensorType)};
  CheckAndConvertUtils::CheckSubClass("x_type", input_args[0]->BuildType(), valid_x_type, prim_name);
  std::set<TypeId> common_valid_types_ = common_valid_types;
  common_valid_types_.insert({kNumberTypeBool});
  CheckAndConvertUtils::CheckTensorTypeValid("x_type", input_args[0]->BuildType(), common_valid_types_, prim_name);

  // Infer shape
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShape("x_shape", input_args[0]->BuildShape(), prim_name);

  return std::make_shared<abstract::AbstractTensor>(x_type, x_shape);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Identity, prim::kPrimIdentity, IdentityInfer);
REGISTER_PRIMITIVE_C(kNameIdentity, Identity);
}  // namespace ops
}  // namespace mindspore

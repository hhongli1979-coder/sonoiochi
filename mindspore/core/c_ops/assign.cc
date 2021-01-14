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
#include <map>
#include <vector>
#include <memory>
#include <string>

#include "c_ops/assign.h"
#include "c_ops/op_utils.h"
#include "ir/dtype/ref.h"

namespace mindspore {
namespace cops {
namespace {
TypePtr AssignInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto Assign_prim = prim->cast<PrimAssignPtr>();
  MS_EXCEPTION_IF_NULL(Assign_prim);
  auto op_name = Assign_prim->name();
  auto infer_dtype = input_args[0]->BuildType();
  // std::set<TypeId> local_bool = {kNumberTypeBool};
  std::set<TypeId> common_valid_types_ = common_valid_types;
  common_valid_types_.insert(kNumberTypeBool);
  if (!infer_dtype->isa<RefKeyType>()) {
    CheckAndConvertUtils::CheckTensorTypeValid("variable", infer_dtype, common_valid_types_, op_name);
  }
  std::set<TypePtr> types;
  for (auto type : common_valid_types_) {
    types.insert(TypeIdToType(type));
  }
  std::map<std::string, TypePtr> arg = {{"value", input_args[1]->BuildType()}};
  CheckAndConvertUtils::CheckScalarOrTensorTypesSame(arg, types, op_name);
  auto tensor_type = infer_dtype->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(tensor_type);
  auto element = tensor_type->element();
  MS_EXCEPTION_IF_NULL(element);
  return element;
}
}  // namespace

AbstractBasePtr AssignInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  std::vector<int64_t> shape;
  return std::make_shared<abstract::AbstractTensor>(AssignInferType(primitive, input_args), shape);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Assign, prim::kPrimAssign, AssignInfer);
REGISTER_PRIMITIVE_C(kNameAssign, Assign);
}  // namespace cops
}  // namespace mindspore

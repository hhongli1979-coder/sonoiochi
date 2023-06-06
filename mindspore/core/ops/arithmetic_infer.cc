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

#include "ops/arithmetic_infer.h"
#include <map>
#include <string>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
abstract::ShapePtr ArithmeticInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  return BroadCastInferShape(prim_name, input_args);
}

TypePtr ArithmeticInferType(const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &input_args,
                            const std::set<TypePtr> &valid_types) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x", input_args[0]->BuildType());
  (void)types.emplace("y", input_args[1]->BuildType());
  return CheckAndConvertUtils::CheckMathBinaryOpTensorType(types, valid_types, prim_name);
}

TypePtr ArithmeticFusionInferType(const PrimitivePtr &primitive,
                                  const std::vector<abstract::AbstractBasePtr> &input_args,
                                  const std::set<TypePtr> &valid_types) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x", input_args[0]->BuildType());
  (void)types.emplace("y", input_args[1]->BuildType());

  std::vector<TypeId> type_ids;
  for (const auto &item : types) {
    MS_EXCEPTION_IF_NULL(item.second);
    if (!item.second->isa<TensorType>()) {
      MS_EXCEPTION(TypeError) << "The primitive[" << prim_name << "]'s input arguments[" << item.first
                              << "] must be Tensor, but got " << item.second->ToString();
    }
    auto tensor_type = item.second->cast<TensorTypePtr>();
    MS_EXCEPTION_IF_NULL(tensor_type);
    auto element = tensor_type->element();
    MS_EXCEPTION_IF_NULL(element);
    type_ids.push_back(element->type_id());
  }
  // Lite dynamic quant scene.
  if (type_ids[0] == kNumberTypeInt8 && type_ids[1] == kNumberTypeFloat32) {
    return input_args[1]->BuildType();
  }
  return input_args[0]->BuildType();
}
}  // namespace ops
}  // namespace mindspore

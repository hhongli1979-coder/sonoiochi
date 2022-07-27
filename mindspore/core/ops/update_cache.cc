/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "ops/update_cache.h"
#include <map>
#include <set>
#include <string>
#include "abstract/ops/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr UpdateCacheInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto input_x = input_args[0]->BuildShape();
  MS_EXCEPTION_IF_NULL(input_x);
  return std::make_shared<abstract::Shape>(std::vector<int64_t>{1});
}

TypePtr UpdateCacheInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_x_type_ptr = input_args[kInputIndex0]->BuildType();
  auto indiecs_type_ptr = input_args[kInputIndex1]->BuildType();
  auto updates_type_ptr = input_args[kInputIndex2]->BuildType();
  auto max_num_type_ptr = input_args[kInputIndex3]->BuildType();
  auto prim_name = primitive->name();
  const std::set<TypePtr> valid_input_x_types = {kInt32, kFloat32, kInt64};
  const std::set<TypePtr> valid_int_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x type", input_x_type_ptr, valid_input_x_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices type", indiecs_type_ptr, valid_int_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("updates type", updates_type_ptr, valid_input_x_types, prim_name);
  (void)CheckAndConvertUtils::CheckTypeValid("max_num type", max_num_type_ptr, valid_int_types, prim_name);

  std::map<std::string, TypePtr> type_dict;
  type_dict.emplace("input_x", input_x_type_ptr);
  type_dict.emplace("updates", updates_type_ptr);
  return CheckAndConvertUtils::CheckTensorTypeSame(type_dict, common_valid_types_with_complex, prim_name);
}
}  // namespace

MIND_API_OPERATOR_IMPL(UpdateCache, BaseOperator);
AbstractBasePtr UpdateCacheInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = UpdateCacheInferType(primitive, input_args);
  auto infer_shape = UpdateCacheInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(UpdateCache, prim::kPrimUpdateCache, UpdateCacheInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
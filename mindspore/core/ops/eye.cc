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

#include "ops/eye.h"
#include <memory>
#include <string>
#include <map>
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr EyeInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto n_ptr = input_args[0]->BuildValue();
  auto m_ptr = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(n_ptr);
  MS_EXCEPTION_IF_NULL(m_ptr);
  auto n_v = GetValue<int64_t>(n_ptr);
  auto m_v = GetValue<int64_t>(m_ptr);
  CheckAndConvertUtils::Check("n value", n_v, kGreaterEqual, 1, prim_name);
  CheckAndConvertUtils::Check("m value", m_v, kGreaterEqual, 1, prim_name);
  std::vector<int64_t> state_shape = {n_v, m_v};
  return std::make_shared<abstract::Shape>(state_shape);
}

TypePtr EyeInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto dtype_value = input_args[2]->BuildValue();
  if (!dtype_value->isa<Type>()) {
    MS_EXCEPTION(TypeError) << "The dtype of Eye is invalid!";
  }
  auto output_type = dtype_value->cast<TypePtr>();
  auto output_type_value = dtype_value->cast<TypePtr>()->type_id();
  const std::set<TypePtr> valid_types = {kInt8,   kInt16,  kInt32,  kInt64,   kUInt8,
                                         kUInt16, kUInt32, kUInt64, kFloat16, kFloat32};
  auto dtype_ret = CheckAndConvertUtils::CheckSubClass("dtype", output_type, valid_types, prim_name);
  const mindspore::HashMap<TypeId, int> type_to_num = {
    {kNumberTypeInt8, 2},    {kNumberTypeInt16, 6},  {kNumberTypeInt32, 3},  {kNumberTypeInt64, 9},
    {kNumberTypeUInt8, 4},   {kNumberTypeUInt16, 7}, {kNumberTypeUInt32, 8}, {kNumberTypeUInt64, 10},
    {kNumberTypeFloat16, 1}, {kNumberTypeFloat32, 0}};
  auto iter = type_to_num.find(output_type_value);
  auto dtype_num = iter->second;
  MS_LOG(ERROR) << "output_type = " << output_type;
  MS_LOG(ERROR) << "dtype_num = " << dtype_num;
  prim->AddAttr("dtype", MakeValue(static_cast<int64_t>(dtype_num)));
  return dtype_ret;
}
}  // namespace
AbstractBasePtr EyeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string op_name = primitive->name();
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, input_num, op_name);
  auto infer_type = EyeInferType(primitive, input_args);
  auto infer_shape = EyeInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Eye, prim::kPrimEye, EyeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

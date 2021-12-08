/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "ops/log_space.h"
#include <memory>
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
// log_space
abstract::ShapePtr LogSpaceInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  // check
  int64_t shape_value = GetValue<int64_t>(primitive->GetAttr("steps"));
  std::vector<int64_t> state_shape = {shape_value};
  return std::make_shared<abstract::Shape>(state_shape);
}

TypePtr LogSpaceInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const std::set<TypePtr> valid_types = {kInt8,   kInt16,  kInt32,   kInt64,   kUInt8,
                                         kUInt16, kUInt32, kUInt64, kFloat16, kFloat32, kFloat64};  std::map<std::string, TypePtr> types;
  (void)types.emplace("start", input_args[0]->BuildType());
  (void)types.emplace("end", input_args[1]->BuildType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
  auto dtype_attr = prim->GetAttr("dtype");
   MS_EXCEPTION_IF_NULL(dtype_attr);
  auto dtype_vaule = static_cast<int>(GetValue<int64_t>(prim->GetAttr("dtype")));
  MS_LOG(INFO) << "The cache kernel not found[" << dtype_vaule;
 
//   auto dtype = dtype_attr->cast<TypePtr>();
//   MS_EXCEPTION_IF_NULL(dtype);
//   (void)CheckAndConvertUtils::CheckTypeValid("output", dtype, valid_types, prim_name);
  auto dtype = GetValue<int64_t>(prim->GetAttr("dtype"));
  if(dtype == 1){
    return kFloat16;
  }
  else{
    return kFloat32;
  }
}

AbstractBasePtr LogSpaceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string op_name = primitive->name();
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, input_num, op_name);
  auto infer_type = LogSpaceInferType(primitive, input_args);
  auto infer_shape = LogSpaceInferShape(primitive, input_args);
  MS_LOG(ERROR) << "end!!!!!!!!!!!!!!!!!![";
  return abstract::MakeAbstract(infer_shape, infer_type);

}
REGISTER_PRIMITIVE_EVAL_IMPL(LogSpace, prim::kPrimLogSpace, LogSpaceInfer, nullptr, false);
}  // namespace ops
}  // namespace mindspore

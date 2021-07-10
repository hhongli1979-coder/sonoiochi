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

#include "log_space.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "../ir/dtype/tensor_type.h"
#include "../utils/check_convert_utils.h"
#include "../abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
//      constexpr auto kLogSpaceInputsNum = 1;
abstract::ShapePtr InferShape(const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
//        CheckAndConvertUtils::CheckInteger("log_space_infer_shape", input_args.size(),
//                                           kEqual, kLogSpaceInputsNum, prim_name);

  auto start_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto end_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto steps_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto base_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  auto dtype_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[4]->BuildShape())[kShape];
  CheckAndConvertUtils::CheckInteger("start_shape rank", start_shape.size(), kEqual, 0, prim_name);
  CheckAndConvertUtils::CheckInteger("end_shape rank", end_shape.size(), kEqual, 0, prim_name);
  CheckAndConvertUtils::CheckInteger("steps_shape rank", steps_shape.size(), kEqual, 0, prim_name);
  CheckAndConvertUtils::CheckInteger("base_shape rank", base_shape.size(), kEqual, 0, prim_name);
  CheckAndConvertUtils::CheckInteger("dtype_shape rank", dtype_shape.size(), kEqual, 0, prim_name);
  auto steps_type = input_args[2]->BuildType();
  int64_t step_value;
  if(steps_type->isa<TensorType>()) {
    auto step_value_tensor = input_args[2]->BuildValue()->cast<tensor::TensorPtr>();
    step_value = *reinterpret_cast<int *>(step_value_tensor->data_c());
    primitive->set_attr("steps", MakeValue(step_value));
  } else {
    step_value = input_args[2]->BuildValue()->cast<Int64ImmPtr>()->value();
  }
  MS_LOG(WARNING) << " ===step_value:=== " << step_value << " type:" << typeid(step_value).name();
  std::vector<int64_t> out_shape = {step_value};
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  // InferType
  std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto start_type = input_args[0]->BuildType();
  auto end_type = input_args[1]->BuildType();
  auto steps_type = input_args[2]->BuildType();
  auto base_type = input_args[3]->BuildType();
  auto dtype_type = input_args[4]->BuildType();
  CheckAndConvertUtils::CheckTypeValid("log_space_start_type", start_type,
                                       {kFloat32}, prim_name);
  CheckAndConvertUtils::CheckTypeValid("log_space_end_type", end_type,
                                       {kFloat32}, prim_name);
  CheckAndConvertUtils::CheckTypeValid("log_space_steps_type", steps_type,
                                       {kInt64}, prim_name);
  CheckAndConvertUtils::CheckTypeValid("log_space_base_type", base_type,
                                       {kFloat32}, prim_name);
  CheckAndConvertUtils::CheckTypeValid("log_space_dtype", dtype_type,
                                       {kInt64}, prim_name);
  if(steps_type->isa<TensorType>()) {
    auto step_value_tensor = input_args[2]->BuildValue()->cast<tensor::TensorPtr>();
    auto step_value = *reinterpret_cast<int *>(step_value_tensor->data_c());
    primitive->set_attr("steps", MakeValue(step_value));
  }
  auto dtype_value = input_args[4]->BuildValue()->cast<Int64ImmPtr>()->value();
  if (dtype_value == 0){
    return kFloat16;
  } else{
    return kFloat32;
  }
}
}  // namespace
AbstractBasePtr LogSpaceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                    InferShape(primitive, input_args)->shape());
}
REGISTER_PRIMITIVE_EVAL_IMPL(LogSpace, prim::kPrimLogSpace, LogSpaceInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
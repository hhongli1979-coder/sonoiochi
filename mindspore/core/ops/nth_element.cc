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
#include <vector>
#include <map>
#include <set>
#include <string>

#include "ops/nth_element.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);

  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShapeTrack())[kShape];
  auto n_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->GetShapeTrack())[kShape];
  CheckAndConvertUtils::CheckInteger("n", n_shape.size(), kEqual, 0, primitive->name());
  CheckAndConvertUtils::CheckInteger("input shape", input_shape.size(), kGreaterEqual, 1, primitive->name());
  
  auto n = input_args[1];
  MS_EXCEPTION_IF_NULL(n);
  auto n_value_ptr = n->BuildValue();
  MS_EXCEPTION_IF_NULL(n_value_ptr);
  auto n_tensor = n_value_ptr->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(n_tensor);
  int n_val = *static_cast<int *>(n_tensor->data_c());
  
  const std::set<TypePtr> valid_types = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("n", input_args[1]->BuildType(), valid_types, primitive->name());
  CheckAndConvertUtils::CheckInteger("n_value", n_val, kGreaterEqual, 0, primitive->name());
  CheckAndConvertUtils::CheckInteger("n_value", n_val, kLessThan, input_shape.back(), primitive->name());
  std::vector<int64_t> out_shape;
  int len = input_shape.size();
  for(int i = 0; i < len - 1; i++){
    out_shape.emplace_back(input_shape[i]);
  }
  auto return_shape = out_shape;
  return std::make_shared<abstract::Shape>(return_shape);
}
TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::cout << "here infer type";
  MS_EXCEPTION_IF_NULL(primitive);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt64, kInt32,
                                        kInt16, kInt8, kUInt8, kUInt16, kFloat64};
  if (input_args.size() == 0) {
    TypePtr weights_empty_type = kFloat32;
    return weights_empty_type;
  } else {
    return CheckAndConvertUtils::CheckTensorTypeValid("output", input_args[0]->BuildType(), valid_types,
                                                      primitive->name());
  }
}
}  // namespace

AbstractBasePtr NthElementInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, input_num, primitive->name());
  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                    InferShape(primitive, input_args)->shape());
}

REGISTER_PRIMITIVE_EVAL_IMPL(NthElement, prim::kPrimNthElement, NthElementInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
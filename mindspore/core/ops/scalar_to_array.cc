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
#include <string>
#include "ops/scalar_to_array.h"

namespace mindspore {
namespace ops {
AbstractBasePtr ScalarToArrayInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  // Infer shape
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShape("x_shape", input_args[0]->BuildShape(), prim_name);
  // Infer type
  auto x_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_type);
  auto x_type_id = x_type->type_id();
  auto x_value = input_args[0]->BuildValue();
  const std::set<TypeId> valid_types = {kNumberTypeInt8,    kNumberTypeInt16,   kNumberTypeInt32,  kNumberTypeInt64,
                                        kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64};
  CheckAndConvertUtils::CheckTensorTypeValid("x_type", x_type, valid_types, prim_name);
  auto abs = std::make_shared<abstract::AbstractTensor>(x_type, std::make_shared<abstract::Shape>(x_shape));
  auto x_tensor = std::make_shared<tensor::Tensor>(x_type_id, x_shape);
  auto mem_size = IntToSize(x_tensor->ElementsNum());
  if (x_type_id == kNumberTypeInt) {
    auto num = GetValue<int32_t>(x_value);
    SetTensorData(x_tensor->data_c(), num, mem_size);
  } else if (x_type_id == kNumberTypeFloat) {
    auto num = GetValue<float>(x_value);
    SetTensorData(x_tensor->data_c(), num, mem_size);
  } else {
    MS_LOG(ERROR) << "ScalarToArray not is supported to flod the constant type" << input_args[0]->ToString();
  }
  abs->set_value(x_tensor);
  return abs;
}
REGISTER_PRIMITIVE_EVAL_IMPL(ScalarToArray, prim::kPrimScalarToArray, ScalarToArrayInfer);
REGISTER_PRIMITIVE_C(kNameScalarToArray, ScalarToArray);
}  // namespace ops
}  // namespace mindspore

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

#include "ops/div.h"
#include "ops/op_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr DivInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  return BroadCastInferShape(prim_name, input_args);
}

TypePtr DivInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto x_dtype = input_args[kInputIndex0]->BuildType();
  auto y_dtype = input_args[kInputIndex1]->BuildType();

  auto valid_type_set = all_types;
  valid_type_set.insert({kTensorType});

  (void)CheckAndConvertUtils::CheckSubClass("x_type", x_dtype, valid_type_set, prim_name);
  (void)CheckAndConvertUtils::CheckSubClass("y_type", y_dtype, valid_type_set, prim_name);

  if (!IsSubType(x_dtype, kTensorType) && !IsSubType(y_dtype, kTensorType)) {
    MS_EXCEPTION(TypeError) << "the x_type " << x_dtype->ToString() << "  y_type " << y_dtype->ToString()
                            << " must have at least one is tensor";
  }
  return x_dtype;
}
}  // namespace

AbstractBasePtr DivInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());

  return abstract::MakeAbstract(DivInferShape(primitive, input_args), DivInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_C(kNameDiv, Div);
}  // namespace ops
}  // namespace mindspore

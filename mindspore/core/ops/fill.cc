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

#include "ops/fill.h"
#include <memory>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr FillInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto shape_value = input_args[1]->BuildValue();
  auto out_shape = CheckAndConvertUtils::CheckAttrTuplePositiveInt("shape", shape_value, primitive->name());
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr FillInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto input_dtype = input_args[0]->cast<abstract::AbstractTypePtr>();
  MS_EXCEPTION_IF_NULL(input_dtype);
  auto dtype_value = input_dtype->BuildValue();
  MS_EXCEPTION_IF_NULL(dtype_value);
  auto dtype = dtype_value->cast<TypePtr>();
  MS_EXCEPTION_IF_NULL(dtype);
  auto valid_types = common_valid_types;
  valid_types.insert(kBool);
  (void)CheckAndConvertUtils::CheckTypeValid("output datatype", dtype, valid_types, prim_name);
  return dtype;
}
}  // namespace

AbstractBasePtr FillInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 3, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto abs = std::make_shared<abstract::AbstractTensor>(FillInferType(primitive, input_args),
                                                        FillInferShape(primitive, input_args));
  return abs;
}

REGISTER_PRIMITIVE_EVAL_IMPL(Fill, prim::kPrimFill, FillInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

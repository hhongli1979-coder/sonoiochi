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

#include "ops/index_put.h"

#include <map>
#include <string>
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr IndexPutInferShape(
    const PrimitivePtr &primitive,
    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x1_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(
      prim_name, input_args, kInputIndex0);
  auto x2_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(
      prim_name, input_args, kInputIndex1);
  auto x2_shape = x2_shape_ptr->shape();
  auto x2_rank = SizeToLong(x2_shape.size());
  (void)CheckAndConvertUtils::CheckInteger("x2 size", x2_rank, kEqual, 1,
                                           prim_name);
  return x1_shape_ptr;
}

TypePtr IndexPutInferType(const PrimitivePtr &prim,
                          const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = prim->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypePtr> valid_types = {
      kFloat16, kFloat32, kFloat64, kUInt8, kUInt16,    kUInt32,    kUInt64,
      kInt8,    kInt16,   kInt32,   kInt64, kComplex64, kComplex128};
  auto x1_type = input_args[kInputIndex0]->BuildType();
  auto x2_type = input_args[kInputIndex1]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x2 type", x2_type,
                                                   valid_types, prim->name());
  return CheckAndConvertUtils::CheckTensorTypeValid("input_x1 type", x1_type,
                                                    valid_types, prim->name());
}
}  // namespace

MIND_API_OPERATOR_IMPL(IndexPut, BaseOperator);
AbstractBasePtr IndexPutInfer(const abstract::AnalysisEnginePtr &,
                              const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  auto shape = IndexPutInferShape(primitive, input_args);
  auto type = IndexPutInferType(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(IndexPut, prim::kPrimIndexPut, IndexPutInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore

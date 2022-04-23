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

#include "ops/densetodense_set_operation.h"

#include <algorithm>
#include <set>
#include <vector>

#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr DenseToDenseSetOperationInferShape(
    const PrimitivePtr &primitive,
    const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger(
      "input numbers", SizeToLong(input_args.size()), kEqual, 2L, prim_name);
  auto x1_shape = input_args[0]->BuildShape();
  auto x2_shape = input_args[1]->BuildShape();
  int64_t output_rank_dim = 0;
  int64_t x1_num = 0;
  int64_t x2_num = 0;
  auto x1_shape_vec =
      CheckAndConvertUtils::ConvertShapePtrToShapeMap(x1_shape)[kShape];
  auto x1_rank = SizeToLong(x1_shape_vec.size());
  auto x2_shape_vec =
      CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2_shape)[kShape];
  auto x2_rank = SizeToLong(x2_shape_vec.size());

  if (!x1_shape->IsDynamic()) {
    (void)CheckAndConvertUtils::CheckInteger("x1_rank", x1_rank, kGreaterEqual,
                                             2, prim_name);
    x1_num = std::accumulate(x1_shape_vec.begin(), x1_shape_vec.end(), 1,
                             std::multiplies<int64_t>());
    if (!x2_shape->IsDynamic()) {
      (void)CheckAndConvertUtils::CheckInteger("x2_rank", x2_rank,
                                               kGreaterEqual, 2, prim_name);
      (void)CheckAndConvertUtils::CheckInteger("x1_rank and x2 rank", x1_rank,
                                               kEqual, x2_rank, prim_name);
      x2_num = std::accumulate(x2_shape_vec.begin(), x2_shape_vec.end(), 1,
                               std::multiplies<int64_t>());
      ShapeVector x1_group_shape_vec;
      x1_group_shape_vec.assign(x1_shape_vec.begin(), x1_shape_vec.end() - 1);

      ShapeVector x2_group_shape_vec;
      x2_group_shape_vec.assign(x2_shape_vec.begin(), x2_shape_vec.end() - 1);

      if (x1_group_shape_vec != x2_group_shape_vec) {
        MS_EXCEPTION(ValueError)
            << prim_name << "x1 x2 two shapes mismatch with each other.";
      }
    }
    output_rank_dim = x1_rank;
  } else {
    (void)CheckAndConvertUtils::CheckInteger("x2_rank", x2_rank, kGreaterEqual,
                                             2, prim_name);
    if (!x2_shape->IsDynamic()) {
      output_rank_dim = x2_rank;
      x2_num = std::accumulate(x2_shape_vec.begin(), x2_shape_vec.end(), 1,
                               std::multiplies<int64_t>());
    } else {
      output_rank_dim = -1;
    }
  }
  int64_t max_num = 0;
  std::string set_operation_str =
      GetValue<std::string>(primitive->GetAttr("set_operation"));
  std::transform(set_operation_str.begin(), set_operation_str.end(),
                 set_operation_str.begin(), ::tolower);
  if ("a-b" == set_operation_str) {
    max_num = x1_num;
  } else if ("b-a" == set_operation_str) {
    max_num = x2_num;
  } else if ("intersection" == set_operation_str) {
    max_num = std::max(x1_num, x2_num);
  } else if ("union" == set_operation_str) {
    max_num = x1_num + x2_num;
  } else {
    MS_EXCEPTION(ValueError)
        << prim_name << "the attr set_operation does not match anything.";
  }
  ShapeVector output_indices_vec = {-1, output_rank_dim};
  ShapeVector output_values_vec = {-1};
  ShapeVector output_shape_vec = {output_rank_dim};

  ShapeVector max_output_indices_vec = {max_num, output_rank_dim};
  ShapeVector max_output_values_vec = {max_num};
  ShapeVector max_output_shape_vec = {output_rank_dim};

  ShapeVector min_output_indices_vec = {0, output_rank_dim};
  ShapeVector min_output_values_vec = {0};
  ShapeVector min_output_shape_vec = {output_rank_dim};

  std::vector<abstract::BaseShapePtr> shape_tuple;
  abstract::ShapePtr output_indices_shape = std::make_shared<abstract::Shape>(
      output_indices_vec, min_output_indices_vec, max_output_indices_vec);
  abstract::ShapePtr output_values_shape = std::make_shared<abstract::Shape>(
      output_values_vec, min_output_values_vec, max_output_values_vec);
  abstract::ShapePtr output_shape = std::make_shared<abstract::Shape>(
      output_shape_vec, min_output_shape_vec, max_output_shape_vec);

  shape_tuple.push_back(output_indices_shape);
  shape_tuple.push_back(output_values_shape);
  shape_tuple.push_back(output_shape);
  return std::make_shared<abstract::TupleShape>(shape_tuple);
}

TuplePtr DenseToDenseSetOperationInferType(
    const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto x1_type = input_args[0]->BuildType();
  auto x2_type = input_args[1]->BuildType();
  if (*x1_type != *x2_type) {
    MS_EXCEPTION(TypeError)
        << prim_name << "the x1_type " << x1_type->ToString()
        << " must be the same as x2_type " << x2_type->ToString();
  }
  const std::set<TypePtr> valid_types = {kInt8,  kInt16, kInt32,
                                         kInt64, kUInt8, kUInt16};
  auto type = CheckAndConvertUtils::CheckTensorTypeValid(
      "values", x1_type, valid_types, prim->name());

  std::vector<TypePtr> type_tuple;
  type_tuple.push_back(kInt64);
  type_tuple.push_back(type);
  type_tuple.push_back(kInt64);
  return std::make_shared<Tuple>(type_tuple);
}
}  // namespace

MIND_API_BASE_IMPL(DenseToDenseSetOperation, PrimitiveC, BaseOperator);
AbstractBasePtr DenseToDenseSetOperationInfer(
    const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infertype = DenseToDenseSetOperationInferType(primitive, input_args);
  auto infershape = DenseToDenseSetOperationInferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}
REGISTER_PRIMITIVE_EVAL_IMPL(DenseToDenseSetOperation,
                             prim::kPrimDenseToDenseSetOperation,
                             DenseToDenseSetOperationInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

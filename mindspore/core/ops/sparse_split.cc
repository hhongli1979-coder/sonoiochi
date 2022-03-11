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

#include "ops/sparse_split.h"
#include <set>

#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr InferShape(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 4L, prim_name);
  auto shape_shape_vec = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  MS_EXCEPTION_IF_CHECK_FAIL(shape_shape_vec.size() == 1, "shape size must be 1 rank");
  ShapeVector output_indices_vec = {-1, SizeToLong(shape_shape_vec[0])};
  ShapeVector output_values_vec = {-1};

  auto num_splits = GetValue<int64_t>(prim->GetAttr("num_split"));

  std::vector<abstract::BaseShapePtr> shape_tuple;
  for (auto i = 0; i < num_splits; i++) {
    abstract::ShapePtr output_indices_shape = std::make_shared<abstract::Shape>(output_indices_vec);
    shape_tuple.push_back(output_indices_shape);
  }
  for (auto i = 0; i < num_splits; i++) {
    abstract::ShapePtr output_values_shape = std::make_shared<abstract::Shape>(output_values_vec);
    shape_tuple.push_back(output_values_shape);
  }
  for (auto i = 0; i < num_splits; i++) {
    abstract::ShapePtr output_shape_shape = std::make_shared<abstract::Shape>(shape_shape_vec);
    shape_tuple.push_back(output_shape_shape);
  }
  return std::make_shared<abstract::TupleShape>(shape_tuple);
}

TuplePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto num_split = GetValue<int64_t>(prim->GetAttr("num_split"));
  auto infer_type = input_args[2]->BuildType();
  MS_EXCEPTION_IF_NULL(infer_type);
  auto type = CheckAndConvertUtils::CheckTensorTypeValid("values", infer_type, common_valid_types_with_complex_and_bool,
                                                         prim->name());
  std::vector<TypePtr> type_tuple;
  for (int64_t i = 0; i < num_split; i++) {
    type_tuple.push_back(kInt64);
  }
  for (int64_t i = 0; i < num_split; i++) {
    type_tuple.push_back(type);
  }
  for (int64_t i = 0; i < num_split; i++) {
    type_tuple.push_back(kInt64);
  }
  return std::make_shared<Tuple>(type_tuple);
}
}  // namespace

AbstractBasePtr SparseSplitInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infertype = InferType(primitive, input_args);
  auto infershape = InferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseSplit, prim::kPrimSparseSplit, SparseSplitInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

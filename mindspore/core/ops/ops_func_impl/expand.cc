/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/expand.h"
#include <string>
#include <memory>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void ExpandInferOutShape(std::vector<int64_t> *output_shape, std::vector<int64_t> x_shape, const int64_t x_rank,
                         const int64_t shape_rank, const ArrayValue<int64_t> shape_value, int64_t max_length,
                         const string prim_name) {
  MS_CHECK_VALUE(shape_rank >= x_rank,
                 CheckAndConvertUtils::FormatCommMsg(
                   "For ", prim_name, ", the size of shape provided(", shape_rank,
                   ") must be greater than or equal to the size of tensor x's shape (", x_rank, ")."));

  int64_t shape_m = 1;
  int64_t sub = shape_rank - x_rank;
  for (int i = 0; i < shape_rank; i = i + 1) {
    if (i >= sub) {
      size_t x_index = LongToSize(i - sub);
      if (x_shape[x_index] != shape_value[i] && x_shape[x_index] > 1 && shape_value[i] > 0) {
        MS_EXCEPTION(ValueError) << "For " << prim_name << ", the expanded size of the tensor ("
                                 << std::to_string(shape_value[i]) << ") must be equal to the existing size ("
                                 << std::to_string(x_shape[x_index]) << ") which is not 1 at dim (" << std::to_string(i)
                                 << ").";
      }
      if (shape_value[i] == abstract::TensorShape::kShapeDimAny) {
        output_shape->push_back(x_shape[x_index]);
        shape_m *= static_cast<int64_t>(x_shape[i]);
        continue;
      }
    }

    output_shape->push_back(shape_value[i]);
    shape_m *= static_cast<int64_t>(shape_value[i]);
  }

  MS_CHECK_VALUE(
    shape_m <= max_length,
    CheckAndConvertUtils::FormatCommMsg(
      "For ", prim_name, ", the number of elements of output must be less than max length: ", max_length, ", but got ",
      shape_m, "! The shape of  output should be reduced or max_length should be increased."));
}

BaseShapePtr ExpandFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto size_data = GetArrayValue<int64_t>(input_args[kIndex1]->GetValue()).value();
  auto size_data_vec = size_data.ToVector();
  for (auto size_item : size_data_vec) {
    MS_CHECK_VALUE(
      size_item >= abstract::TensorShape::kShapeDimAny,
      CheckAndConvertUtils::FormatCommMsg(
        "For ", prim_name, ", the expanded size of the tensor has invalid shape value :", size_data.ToString()));
  }

  if (size_data_vec.size() == 0) {
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::TensorShape>(dyn_output);
  }

  auto x_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (IsDynamicRank(x_shape)) {
    return std::make_shared<abstract::TensorShape>(size_data_vec);
  }

  const int64_t max_length = 1000000;
  auto x_rank = x_shape.size();
  auto shape_rank = size_data_vec.size();

  ShapeVector output_shape;
  ExpandInferOutShape(&output_shape, x_shape, x_rank, shape_rank, size_data, max_length, prim_name);

  return std::make_shared<abstract::TensorShape>(output_shape);
}

TypePtr ExpandFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kIndex0]->GetType()->Clone();
}
}  // namespace ops
}  // namespace mindspore

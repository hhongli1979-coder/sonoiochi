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
#include "ops/ops_func_impl/broadcast_to.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr BroadcastToFuncImpl::InferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  MS_LOG(ERROR) << "==========";
  auto prim_name = primitive->name();
  auto x_shape_ptr = input_args[kIndex0]->GetShape();
  auto x_shape_vec = x_shape_ptr->GetShapeVector();
  auto shape_value_ptr = input_args[kIndex1]->GetValue();
  auto shape_value_opt = GetArrayValue<int64_t>(shape_value_ptr);

  // if (!shape_value_opt.has_value() || IsDynamicRank(x_shape_vec)) {
  // target shape is Any
  if (!shape_value_opt.has_value()) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }
   MS_LOG(ERROR) << "==========x_shape_vec: " << x_shape_vec;
   MS_LOG(ERROR) << "==========shape: " << shape_value_opt.value().ToVector();
  // input shape is [-2], inferred shape is determined by target shape.
  if (x_shape_vec.size() == 1 && x_shape_vec.front() == -2) {
    MS_LOG(ERROR) << "==========";
    ShapeVector output_shape;
    auto shape_array = shape_value_opt.value();
    for (size_t i = 0; i < shape_array.size(); i++) {
      if (shape_array.IsValueUnknown(i)) {
        output_shape.push_back(abstract::Shape::kShapeDimAny);
      } else {
        output_shape.push_back(shape_array[i]);
      }
    }
    MS_LOG(ERROR) << "==========output_shape: " << output_shape;
    return std::make_shared<abstract::Shape>(output_shape);
  }
  MS_LOG(ERROR) << "==========";
  auto shape_array = shape_value_opt.value();
  auto offset = shape_array.size() - x_shape_vec.size();
  MS_LOG(ERROR) << "==========offset: " << offset;
  if (offset < 0) {
    MS_EXCEPTION(ValueError) << "Not support shapes for broadcast, x_shape: " << x_shape_vec
                             << ", target shape: " << shape_array.ToString() << ".";
  }
  // first part: cannot contain -1
  MS_LOG(ERROR) << "==========x_shape_vec: " << x_shape_vec;
  MS_LOG(ERROR) << "==========shape_array: " << shape_array.ToVector();
  for (size_t i = 0; i < offset; i++) {
    if (shape_array.IsValueUnknown(i)) {
      continue;
    }
    if (shape_array[i] == -1) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "', -1 in init shape is in an incompatible "
                                  "location with given input tensor, -1 index in init shape: "
                               << i << " but -1 can only be in index " << x_shape_vec.size()
                               << " onwards for this input.";
    }
  }

  // second part: if they're not -1 or 1 and not equal, incompatible.
  for (size_t i = 0; i < x_shape_vec.size(); i++) {
    if (shape_array.IsValueUnknown(i + offset)) {
      continue;
    }
    if ((shape_array[i + offset] != x_shape_vec[i] && x_shape_vec[i] != 1 && x_shape_vec[i] != -1) ||
        (shape_array[i + offset] == 1 && x_shape_vec[i] != 1 && x_shape_vec[i] != -1)) {
      MS_EXCEPTION(ValueError) << "Not support shapes for broadcast, x_shape: " << ShapeVectorToString(x_shape_vec)
                               << ", target shape: " << VectorToString(shape_array.ToVector());
    }
  }
  MS_LOG(ERROR) << "==========";
  ShapeVector output_shape;
  for (size_t i = 0; i < shape_array.size(); i++) {
    if (i < offset) {
      if (shape_array.IsValueUnknown(i)) {
        output_shape.push_back(abstract::Shape::kShapeDimAny);
      } else {
        output_shape.push_back(shape_array[i]);
      }
    } else {
      if ((x_shape_vec[i - offset] != 1 && x_shape_vec[i - offset] != -1) ||
          (x_shape_vec[i - offset] == 1 && shape_array[i] == 1)) {
        output_shape.push_back(x_shape_vec[i - offset]);
      } else if (!shape_array.IsValueUnknown(i) && shape_array[i] != 1 && shape_array[i] != -1) {
        output_shape.push_back(shape_array[i]);
      } else if (shape_array.IsValueUnknown(i)) {
        output_shape.push_back(abstract::Shape::kShapeDimAny);
      } else if (shape_array[i] == 1) {
        output_shape.push_back(1);
      } else if (shape_array[i] == -1 && x_shape_vec[i - offset] == 1) {
        output_shape.push_back(abstract::Shape::kShapeDimAny);
      } else if (shape_array[i] == -1 && x_shape_vec[i - offset] == -1) {
        output_shape.push_back(abstract::Shape::kShapeDimAny);
      }
    }
  }
  MS_LOG(ERROR) << "==========output_shape: " << output_shape;
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr BroadcastToFuncImpl::InferType(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type = input_args[kIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type;
}
}  // namespace ops
}  // namespace mindspore

// shape (Any, -1, 2, 3)
// x_shape (2, -1)

// 1. 前面有 -1 不行
// 2. 前面any -> -1, 前面n -> n
// 3. 后面: any + n -> n, any + 1 -> any,   any + (-1) -> -1
//         -1 + n -> n,   -1 + 1 -> 1,     -1 + (-1) -> -1
//         1 + n  -> x,   1 + 1 -> 1,      1 + (-1)  -> 1
//         n + n -> n,    n + 1 -> n,      n + (-1) -> n    // 大前提 n == n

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
#include <map>
#include <vector>
#include <string>
#include <memory>
#include <set>
#include "ops/op_utils.h"
#include "ops/ops_func_impl/polar.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr PolarFuncImpl::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  // Get abs tensor shape
  auto abs_shape_ptr = input_args[kInputIndex0]->GetShape();
  const auto &abs_shape = abs_shape_ptr->GetShapeVector();
  // Get angle shape
  auto angle_shape_ptr = input_args[kInputIndex1]->GetShape();
  const auto &angle_shape = angle_shape_ptr->GetShapeVector();

  if (IsDynamicRank(angle_shape)) {
    return std::make_shared<abstract::Shape>(abs_shape);
  }
  if (IsDynamicRank(abs_shape)) {
    return std::make_shared<abstract::Shape>(angle_shape);
  }

  // both abs and angle's shape are not dynamic rank
  if (abs_shape.size() != angle_shape.size()) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << "shape of abs and angle should have same size, but got abs shape size: "
                             << abs_shape.size() << " and angle shape size: " << angle_shape.size() << ".";
  }

  if (MS_UNLIKELY(abs_shape != angle_shape && !IsDynamic(abs_shape) && !IsDynamic(angle_shape))) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name
                             << ", shape of inputs should be the same, but get shape of input[0] : " << abs_shape
                             << " , shape of input[1] : " << angle_shape << " .";
  }
  auto output_shape = abs_shape;
  for (size_t idx = 0; idx < output_shape.size(); ++idx) {
    output_shape[idx] = (output_shape[idx] == -1) ? angle_shape[idx] : output_shape[idx];
  }
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr PolarFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto abs_input_type = input_args[0]->GetType();
  auto abs_input_tensor = abs_input_type->cast<TensorTypePtr>();
  TypeId abs_input_tensor_id = abs_input_tensor->element()->type_id();
  if (abs_input_tensor_id == kNumberTypeFloat32) {
    return std::make_shared<TensorType>(kComplex64);
  } else if (abs_input_tensor_id == kNumberTypeFloat64) {
    return std::make_shared<TensorType>(kComplex128);
  } else {
    MS_EXCEPTION(TypeError) << "For " << primitive->name() << " abs type should be either float32 or float64, but got "
                            << abs_input_tensor_id;
  }
}
}  // namespace ops
}  // namespace mindspore

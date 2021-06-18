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

#include "ops/dynamic_broadcast_to.h"

#include <set>
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 2, prim_name);
  auto input_x = CheckAndConvertUtils::GetTensorInputShape(input_args, 0, prim_name);
  auto input_y = input_args[1];
  MS_EXCEPTION_IF_NULL(input_y);
  abstract::ShapePtr y_shape;
  auto y_value = input_y->BuildValue();
  MS_EXCEPTION_IF_NULL(y_value);
  if (input_y->isa<abstract::AbstractTensor>()) {
    MS_LOG(ERROR) << "==wn dynamicbroadcast input shape is a AbstractTensor";
    if (y_value->isa<tensor::Tensor>()) {
      MS_LOG(ERROR) << "==wn dynamicbroadcast input shape is a Tensor";
      auto y_tensor = y_value->cast<tensor::TensorPtr>();
      auto tensor_type = input_y->BuildType();
      y_shape = CheckAndConvertUtils::GetTensorInputShape(input_args, 1, prim_name);
      if (tensor_type->cast<TensorTypePtr>()->element()->type_id() == kNumberTypeInt32) {
        auto shape_data = reinterpret_cast<int *>(y_tensor->data_c());
        MS_EXCEPTION_IF_NULL(shape_data);
        std::vector<int64_t> shape_value;
        for (size_t i=0; i< LongToSize(y_shape->shape()[0]); i++) {
          shape_value.push_back(static_cast<int64_t>(*shape_data));
          ++shape_data;
        }
        return std::make_shared<abstract::Shape>(shape_value);
      }
      auto shape_data2 = reinterpret_cast<int64_t *>(y_tensor->data_c());
      std::vector<int64_t> shape_value2 = {shape_data2, shape_data2 + y_shape->shape()[0]};
      return std::make_shared<abstract::Shape>(shape_value2);
    }
    y_shape = CheckAndConvertUtils::GetTensorInputShape(input_args, 1, prim_name);
    auto shape_value = y_shape->shape();
    if (shape_value.size() != 1) {
      MS_EXCEPTION(TypeError) << "shape size error: " << shape_value.size();
    }
    std::vector<int64_t> output_shape;
    std::vector<int64_t> max_shape;
    std::vector<int64_t> min_shape;
    if (y_shape->IsDynamic()) {
      output_shape.push_back(-2);
      // min_shape ?
      // max_shape ?
    } else {
      auto out_dims = y_shape->shape()[0];
      for (size_t i=0; i < LongToSize(out_dims); i++) {
        output_shape.push_back(-1);
        min_shape.push_back(1);
        max_shape.push_back(50); // max_shape ?
      }
    }
    return std::make_shared<abstract::Shape>(output_shape, min_shape, max_shape);
  } else if (y_value->isa<ValueTuple>()) {
    auto out_shape = GetValue<std::vector<int64_t>>(y_value);
    return std::make_shared<abstract::Shape>(out_shape);
  }
  MS_EXCEPTION(TypeError) << "input args must be tensor or tuple.";
}

TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_dtype = input_args[0]->BuildType()->cast<TensorTypePtr>();
  std::set<TypePtr> template_types = {kTensorType};
  CheckAndConvertUtils::CheckSubClass("x_dtype", x_dtype, template_types, prim->name());
  return x_dtype->element();
}
}  // namespace

AbstractBasePtr DynamicBroadcastToInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(InferShape(primitive, input_args), InferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(DynamicBroadcastTo, prim::kPrimDynamicBroadcastTo, DynamicBroadcastToInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
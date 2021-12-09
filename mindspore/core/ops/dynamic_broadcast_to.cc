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
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 2;
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, kInputsNum, prim_name);
  auto input_y = input_args[1];
  MS_EXCEPTION_IF_NULL(input_y);
  abstract::ShapePtr y_shape;
  auto y_value = input_y->BuildValue();
  MS_EXCEPTION_IF_NULL(y_value);
  if (input_y->isa<abstract::AbstractTensor>()) {
    if (y_value->isa<tensor::Tensor>()) {
      auto shape_value = CheckAndConvertUtils::CheckTensorIntValue("shape", y_value, prim_name);
      auto shape_ptr = CheckAndConvertUtils::GetTensorInputShape("ReduceSum", input_args, 0);
      if (!shape_ptr->IsDynamic()){
          std::cout<<"当前形状已经是静态的了，在这里判断是否可以广播："<<std::endl;
          auto prim_name = primitive->name();
          auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
          std::cout<<"确定的输入值为："<<x_shape<<std::endl;
          auto input_x = CheckAndConvertUtils::CheckTensorIntValue("shape", y_value, prim_name);
          std::cout<<"获取的目标shape为： "<<input_x<<std::endl;
          CheckAndConvertUtils::Check("x shape", SizeToLong(x_shape.size()), kLessEqual, "input_x", SizeToLong(input_x.size()),
                                      prim_name);
          auto outer_dim_offset = input_x.size() - x_shape.size();
          bool flag = true;
          if (input_x.end() == find(input_x.begin(), input_x.end(), -1)) {
            flag = false;
          } else {
            flag = true;
          }

          if (flag) {
            for (size_t i = 0; i < input_x.size(); i++) {
              if (input_x[i] == -1) {
                if (i < outer_dim_offset) {
                  MS_EXCEPTION(ValueError) << " -1 in init shape is in an incompatible "
                                              "location with given input tensor, -1 index in init shape: "
                                           << i << " but -1 can only be in index" << x_shape.size()
                                           << "onwards for this input.";
                }
                input_x[i] = x_shape[i - outer_dim_offset];
              }
            }
          }
          auto x_shape_ptr = std::make_shared<abstract::Shape>(input_x);
          for (size_t i = 0; i < x_shape.size(); i++) {
            if (input_x[i + outer_dim_offset] != x_shape[i] && x_shape[i] != 1) {
              MS_EXCEPTION(ValueError) << "Not support shapes for broadcast, x_shape: "
                                       << input_args[0]->BuildShape()->ToString()
                                       << ", target shape: " << x_shape_ptr->ToString();
            }
          }
          }
      return std::make_shared<abstract::Shape>(shape_value);
    }
    y_shape = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, 1);
    auto shape_value = y_shape->shape();
    if (shape_value.size() != 1) {
      MS_EXCEPTION(TypeError) << "shape size error: " << shape_value.size();
    }
    std::vector<int64_t> output_shape;
    std::vector<int64_t> max_shape;
    std::vector<int64_t> min_shape;
    if (y_shape->IsDynamic()) {
      // max shape unknown
      output_shape.push_back(-2);
    } else {
      auto out_dims = LongToSize(y_shape->shape()[0]);
      for (size_t i = 0; i < out_dims; i++) {
        output_shape.push_back(-1);
      }
      auto min_value = input_y->cast<abstract::AbstractTensorPtr>()->get_min_value();
      auto max_value = input_y->cast<abstract::AbstractTensorPtr>()->get_max_value();
      if (!min_value || !max_value) {
        MS_EXCEPTION(ValueError) << "For BroadcastTo, inputs['shape'] min or max value is empty.";
      }
      min_shape = GetValue<std::vector<int64_t>>(min_value);
      max_shape = GetValue<std::vector<int64_t>>(max_value);
      if (min_shape.size() != out_dims || max_shape.size() != out_dims) {
        MS_EXCEPTION(ValueError) << "For BroadcastTo, inputs['shape'] min or max value not match with out dims.";
      }
    }
    return std::make_shared<abstract::Shape>(output_shape, min_shape, max_shape);
  } else if (input_y->isa<abstract::AbstractTuple>()) {
    auto out_shape = GetValue<std::vector<int64_t>>(y_value);
    return std::make_shared<abstract::Shape>(out_shape);
  }
  MS_EXCEPTION(TypeError) << "For BroadcastTo, input args must be tensor or tuple.";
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
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 2;
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, kInputsNum, prim_name);
  auto infer_shape=InferShape(primitive,input_args);
  auto infer_type=InferType(primitive,input_args);
  return abstract::MakeAbstract(infer_shape,infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(DynamicBroadcastTo, prim::kPrimDynamicBroadcastTo, DynamicBroadcastToInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

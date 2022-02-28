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

#include "ops/expand.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
namespace {
template <typename T>
std::vector<int64_t> ExpandInferOutShape(std::vector<int64_t> output_shape, std::vector<int64_t> x_shape,
                                         const int64_t x_shape_size, const int64_t shape_size,
                                         tensor::TensorPtr shape_tensor, int64_t max_length) {
  auto input_shape_ptr = reinterpret_cast<T *>(shape_tensor->data_c());
  auto shape_m = 1;
    if (shape_size >= x_shape_size){
      int64_t sub = shape_size - x_shape_size;
      std::cout<<"sub:"<<sub<<std::endl;
      for (int i = 0; i < shape_size; i = i + 1){
        if (i >= sub){
          std::cout<<"x_shape[i-sub]:"<<x_shape[i-sub]<<std::endl;
          std::cout<<"input_shape_ptr[i]:"<<input_shape_ptr[i]<<std::endl;
          if (x_shape[i-sub] != input_shape_ptr[i]){
            if (input_shape_ptr[i] != -1){
              if (x_shape[i-sub] != 1){
                MS_EXCEPTION(ValueError) << "The expanded size of the tensor (" << std::to_string(input_shape_ptr[i])
                                         << ") must match the existing size (" << std::to_string(x_shape[i-sub])
                                         << ") at non-singleton dimension " << std::to_string(i);
              }
            } else {
              output_shape.push_back(x_shape[i-sub]);
              std::cout<<"output_shape:"<<output_shape<<std::endl;
              shape_m *= input_shape_ptr[i];
              std::cout<<"shape_m:"<<shape_m<<std::endl;
              continue;
            }
          }
        } else {
          if (input_shape_ptr[i] == -1){
            MS_EXCEPTION(ValueError) << "The expanded size of the tensor (" << std::to_string(input_shape_ptr[i])
                                     << ") isn't allowed in a leading, non-existing dimension" << std::to_string(i) << ")";
          }
        }
        output_shape.push_back(input_shape_ptr[i]);
        std::cout<<"output_shape:"<<output_shape<<std::endl;
        shape_m *= input_shape_ptr[i];
        std::cout<<"shape_m:"<<shape_m<<std::endl;
      }
    } else {
      MS_EXCEPTION(ValueError) << "the number of sizes provided (" << std::to_string(shape_size)
                               << ") must be greater or equal to the number of dimensions in the tensor ("
                               << std::to_string(x_shape_size) << ")";
    }
    std::cout<<"output_shape:"<<output_shape<<std::endl;
    std::cout<<"shape_m:"<<shape_m<<std::endl;
    if (shape_m > max_length) {
      MS_EXCEPTION(ValueError) << "The number of elements of output must be less than max length: " << max_length
                               << ", but got " << shape_m
                               << "! The shape of  output should be reduced or max_length should be increased";
    }
  return output_shape;
}

abstract::ShapePtr ExpandInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::cout<<"动态shape检验--------------------------------------------------------"<<std::endl;
  const int64_t shape_dim = 1;
  MS_EXCEPTION_IF_NULL(primitive);
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  std::cout<<"x_shape:"<<x_shape<<std::endl;
  auto shape = input_args[1]->cast<abstract::AbstractTensorPtr>();
  std::cout<<"shape:"<<shape<<std::endl;
  MS_EXCEPTION_IF_NULL(shape);
  auto shape_value_ptr = shape->BuildValue();
  std::cout<<"shape_value_ptr:"<<shape_value_ptr<<std::endl;
  MS_EXCEPTION_IF_NULL(shape_value_ptr);
  auto shape_tensor = shape_value_ptr->cast<tensor::TensorPtr>();
  std::cout<<"shape_tensor:"<<shape_tensor<<std::endl;
  auto shape_ptr = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape]);
  std::cout<<"shape_ptr:"<<shape_ptr<<std::endl;
  auto shape_v = shape_ptr->shape();
  std::cout<<"shape_v:"<<shape_v<<std::endl;
  std::cout<<"shape_v.size():"<<shape_v.size()<<std::endl;
  std::cout<<"shape_dim"<<shape_dim<<std::endl;
  if (shape_v.size() != shape_dim) {
    MS_EXCEPTION(ValueError) << "The input tensor must be a 1-D tensor.";
  }
  const int64_t x_shape_size = x_shape.size();
  std::cout<<"x_shape_size:"<<x_shape_size<<std::endl;
  const int64_t shape_size = shape_v[0];
  std::cout<<"shape_size:"<<shape_size<<std::endl;
  auto shape_type = input_args[1]->BuildType();
  MS_EXCEPTION_IF_NULL(shape_type);
  auto shape_type_id = shape_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(shape_type_id);
  auto shape_type_element = shape_type_id->element();
  MS_EXCEPTION_IF_NULL(shape_type_element);
  auto max_length_ptr = primitive->GetAttr("max_length");
  std::cout<<"max_length_ptr:"<<max_length_ptr<<std::endl;
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  std::cout<<"max_length:"<<max_length<<std::endl;
  std::cout<<"input_args[1]->BuildValue():"<<input_args[1]->BuildValue()<<std::endl;
  std::cout<<"input_args[1]->BuildValue()->isa<AnyValue>()"<< input_args[1]->BuildValue()->isa<AnyValue>()<<std::endl;
  std::cout<<"input_args[1]->BuildValue()->isa<None>()"<< input_args[1]->BuildValue()->isa<None>()<<std::endl;
  if (!input_args[1]->BuildValue()->isa<AnyValue>() && !input_args[1]->BuildValue()->isa<None>()){
    std::cout<<"第二轮调用动态shape--------------------------------------------------------"<<std::endl;
    std::vector<int64_t> output_shape;
    if (shape_type_element->type_id() == kNumberTypeInt16) {
      output_shape = ExpandInferOutShape<int16_t>(output_shape,x_shape, x_shape_size, shape_size, shape_tensor, max_length);
    } else if (shape_type_element->type_id() == kNumberTypeInt32) {
      output_shape = ExpandInferOutShape<int32_t>(output_shape,x_shape, x_shape_size, shape_size, shape_tensor, max_length);
    } else if (shape_type_element->type_id() == kNumberTypeInt64) {
      output_shape = ExpandInferOutShape<int64_t>(output_shape,x_shape, x_shape_size, shape_size, shape_tensor, max_length);
    }
    return std::make_shared<abstract::Shape>(output_shape);
  } else {
    std::cout<<"第一轮调用动态shape--------------------------------------------------------"<<std::endl;
    const uint32_t input_shapes = static_cast<uint32_t>(std::pow(max_length, 1.0 / shape_size));
    std::vector<int64_t> output_shape;
    ShapeVector shape_min;
    ShapeVector shape_max;
    for (int i = 0; i < shape_size; i++) {
      output_shape.push_back(abstract::Shape::SHP_ANY);
      shape_min.push_back(0);
      shape_max.push_back(input_shapes);
    }
    std::cout<<"shape_min:"<<shape_min<<std::endl;
    std::cout<<"shape_max:"<<shape_max<<std::endl;
    std::cout<<"output_shape:"<<output_shape<<std::endl;
    return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
  }
}

TypePtr ExpandInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::cout<<"Type检验--------------------------------------------------------"<<std::endl;
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  TypePtr x_type = input_args[0]->BuildType();
  std::cout<<"x_type:"<<x_type<<std::endl;
  TypePtr shape_type = input_args[1]->BuildType();
  std::cout<<"shape_type:"<<shape_type<<std::endl;
  std::set<TypePtr> x_valid_types = {kFloat16, kFloat32, kInt32, kInt8, kUInt8};
  std::set<TypePtr> shape_valid_types = {kInt16, kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, x_valid_types, primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("shape", shape_type, shape_valid_types, primitive->name());
  return x_type;
}
}  // namespace

AbstractBasePtr ExpandInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  auto infer_type = ExpandInferType(primitive, input_args);
  auto infer_shape = ExpandInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Expand, prim::kPrimExpand, ExpandInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

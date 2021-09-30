/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "ops/blackman_window.h"
#include <algorithm>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {

// 2. 匿名空间内定义算子推理需调用的函数。
namespace {

// 3. 匿名空间内定义算子输出Shape推理函数。
abstract::ShapePtr BlackmanWindowInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  if (input_args[0]->isa<abstract::AbstractTensor>() && !input_args[0]->BuildValue()->isa<AnyValue>()
      && !input_args[0]->BuildValue()->isa<None>()){
    auto window_length = input_args[0]->cast<abstract::AbstractTensorPtr>();
    MS_LOG(INFO) << "MS=====   window_length:" << window_length;
    auto window_length_value_ptr = window_length->BuildValue();
    MS_EXCEPTION_IF_NULL(window_length_value_ptr);
    MS_LOG(INFO) << "MS=====   window_length:" << window_length_value_ptr;
    auto window_length_tensor = window_length_value_ptr->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(window_length_tensor);
    auto input_type = input_args[0]->BuildType();
    MS_EXCEPTION_IF_NULL(input_type);
    MS_LOG(INFO) << "MS=====   input_type:" << input_type;
    auto input_type_id = input_type->cast<TensorTypePtr>();
    MS_LOG(INFO) << "MS=====   input_type_id:" << input_type_id;
    auto input_type_element = input_type_id->element();
    MS_LOG(INFO) << "MS=====   input_type_element:" << input_type_element;
    ShapeVector out_shape = {};
    if (input_type_element->type_id() == kNumberTypeInt32) {
      auto window_length_ptr = reinterpret_cast<int *>(window_length_tensor->data_c());
      int64_t window_length_value = static_cast<int64_t>(*window_length_ptr);
      if (window_length_value != 0 ){
        out_shape.push_back(window_length_value);
      }
    }else if (input_type_element->type_id() == kNumberTypeInt64){
      auto window_length_ptr = reinterpret_cast<int64_t *>(window_length_tensor->data_c());
      int64_t window_length_value = static_cast<int64_t>(*window_length_ptr);
      if (window_length_value != 0 ){
        out_shape.push_back(window_length_value);
      }
    }
    return std::make_shared<abstract::Shape>(out_shape);
    }else{
      MS_LOG(EXCEPTION) << "Input must be a const Tensor";
    }
  // auto op_name = primitive->name();
  // // 输入个数校验
  // const int64_t input_num = 2;
  // (void)CheckAndConvertUtils::CheckInteger("Lstsq infer", SizeToLong(input_args.size()), kEqual, input_num, op_name);
  // // 输入shape校验
  // auto window_length_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  // auto window_length_shape = window_length_shape_map[kShape];
  // if (x_shape.size() != 0) {
  //   MS_EXCEPTION(ValueError) << "The dimension of window length must be equal to 0, while got x_dim: " << x_shape.size() << ".";
  // }
  // // 推理输出shape
  // auto get_y_temp = input_args[1]->cast<abstract::AbstractTensorPtr>();
  // MS_EXCEPTION_IF_NULL(get_y_temp);
  // if(input_args[0]->BuildType()->type_id() == kNumberTypeInt32){
  //   auto infer_shape = GetValue<int32_t>(get_y_temp->BuildValue());
  // }
  // else if (input_args[0]->BuildType()->type_id() == kNumberTypeInt64){
  //   auto infer_shape = GetValue<int64_t>(get_y_temp->BuildValue());
  // }
  // return std::make_shared<abstract::Shape>(infer_shape);
}

// 4. 匿名空间内定义算子输出Type推理函数。
TypePtr BlackmanWindowInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto input_type = input_args[0]->BuildType();
  const std::set<TypePtr> valid_types = {kInt32, kInt64};
  CheckAndConvertUtils::CheckTensorTypeValid("input_dtype", input_type, valid_types, prim->name());
  auto dtype_attr = prim->GetAttr("dtype");
  auto infer_type = dtype_attr->cast<TypePtr>();
  return infer_type;
  // // 输入type校验
  // MS_EXCEPTION_IF_NULL(prim);
  // const std::set<TypePtr> valid_types = {kInt32, kInt64};
  
  // std::map<std::string, TypePtr> types;
  // (void)types.emplace("window_length", input_args[0]->BuildType());;
  // return CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
  
  // // 推理输出type
  // auto dtype = GetValue<int64_t>(primitive->GetAttr("dtype")); 
  // return dtype;
}
}  // namespace

// 1. 实现类外算子推理函数。
AbstractBasePtr BlackmanWindowInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  // 如果将Infer函数直接放在MakeAbstract中，由于编译器差异会导致两个函数执行顺序有差异，一般情况下要求先校验type再校验shape。 
  // 因此为了保证执行顺序的确定性，建议先单独调用InferType、InferShape, 然后再用MakeAbstract对返回值进行包装。
  MS_EXCEPTION_IF_NULL(primitive);
  // 定义输入个数的常量值
  const int64_t input_num = 1;
  // 校验输入个数
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = BlackmanWindowInferType(primitive, input_args);
  auto infer_shape = BlackmanWindowInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

// 5. 宏定义REGISTER_PRIMITIVE_EVAL_IMPL用于注册算子推理函数。
REGISTER_PRIMITIVE_EVAL_IMPL(BlackmanWindow, prim::kPrimBlackmanWindow, BlackmanWindowInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
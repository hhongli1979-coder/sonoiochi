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


#include <algorithm>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "ops/blackman_window.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {

namespace {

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
    MS_EXCEPTION_IF_NULL(input_type_id);
    MS_LOG(INFO) << "MS=====   input_type_id:" << input_type_id;
    auto input_type_element = input_type_id->element();
    MS_LOG(INFO) << "MS=====   input_type_element:" << input_type_element;
    MS_EXCEPTION_IF_NULL(input_type_element);
    std::vector<int64_t> out_shape;
    if (input_type_element->type_id() == kNumberTypeInt32) {
      MS_LOG(INFO) << "11" ; 
      auto window_length_ptr = reinterpret_cast<int *>(window_length_tensor->data_c());
      MS_LOG(INFO) << "12" ; 
      int64_t window_length_value = static_cast<int64_t>(*window_length_ptr);
      MS_LOG(INFO) << "13" ; 
      if (window_length_value != 0 ){
        MS_LOG(INFO) << "14： " << window_length_value; 
        out_shape.push_back(window_length_value);
      }
    }else if (input_type_element->type_id() == kNumberTypeInt64){
      MS_LOG(INFO) << "21" ;  
      auto window_length_ptr = reinterpret_cast<int64_t *>(window_length_tensor->data_c());
      MS_LOG(INFO) << "22" ; 
      int64_t window_length_value = static_cast<int64_t>(*window_length_ptr);
      MS_LOG(INFO) << "23" ; 
      if (window_length_value != 0 ){
        MS_LOG(INFO) << "24" ; 
        out_shape.push_back(window_length_value);
      }
    }
    MS_LOG(INFO) << "3---------InferShape: " <<  out_shape[0];
    return std::make_shared<abstract::Shape>(out_shape);
  }else{
      MS_LOG(EXCEPTION) << "Input must be a const Tensor";
  }
}

TypePtr BlackmanWindowInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto input_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  const std::set<TypePtr> valid_types = {kInt32, kInt64};
  CheckAndConvertUtils::CheckTensorTypeValid("input_dtype", input_type, valid_types, prim->name());
  MS_LOG(INFO) << "41" ;
  auto dtype_attr = prim->GetAttr("dtype");
  MS_EXCEPTION_IF_NULL(dtype_attr);
  MS_LOG(INFO) << "42" ;
  auto infer_type = dtype_attr->cast<TypePtr>();
  MS_EXCEPTION_IF_NULL(infer_type);
  MS_LOG(INFO) << "43" ;
  return infer_type;
}
}  // namespace

AbstractBasePtr BlackmanWindowInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, 
                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = BlackmanWindowInferType(primitive, input_args);
  auto infer_shape = BlackmanWindowInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(BlackmanWindow, prim::kPrimBlackmanWindow, BlackmanWindowInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore
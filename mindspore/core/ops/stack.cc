/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/stack.h"
#include<variant>

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr StackInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  std::cout<<"进入stackinfer"<<std::endl;
  if (input_args.size() != 1) {
    MS_LOG(ERROR) << "Invalid output size:" << input_args.size();
  }
  if (input_args.size() < 1) {
    MS_LOG(ERROR) << "Invalid input size " << input_args.size();
  }
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto max_length_ptr = primitive->GetAttr("max_length");
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  std::cout<<"input_args[0]= "<<input_args[0]<<std::endl;
  if(input_args[0]->isa<abstract::AbstractList>()){
      auto input_tuple=input_args[0]->cast<abstract::AbstractListPtr>();
      MS_EXCEPTION_IF_NULL(input_tuple);
      std::cout<<"input_tuple= "<<input_tuple<<std::endl;
      auto elements = input_tuple->elements();
      std::cout<<"----------------------------------- "<<std::endl;
      const int64_t kOneNum = 1;
      (void)CheckAndConvertUtils::CheckInteger("concat element num", SizeToLong(elements.size()), kGreaterEqual, kOneNum,
                                               primitive->name());
      auto element0 = elements[0]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(element0);
      auto shape_ptr = std::make_shared<abstract::Shape>(
        CheckAndConvertUtils::ConvertShapePtrToShapeMap(elements[1]->BuildShape())[kShape]);
      auto shape_v = shape_ptr->shape();
      std::cout<<"shape_ptr= "<<shape_ptr<<std::endl;
      std::cout<<"shape_v= "<<shape_v<<std::endl;
      std::cout<<"elements[0]->BuildValue()->isa<AnyValue>()="<<elements[0]->BuildValue()->isa<AnyValue>()<<std::endl;
      if (!elements[0]->BuildValue()->isa<AnyValue>() && !elements[0]->BuildValue()->isa<None>()) {
          auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(element0->BuildShape())[kShape];
          std::cout<<"input_shape= "<<input_shape<<std::endl;
          std::cout<<"input_shape.size= "<<input_shape.size()<<std::endl;
          for (size_t i = 1; i < elements.size(); ++i) {
            std::cout<<"-------------进入for循环,判断待stack的shape是否一致---------- "<<std::endl;
            auto input_shape_tmp = CheckAndConvertUtils::ConvertShapePtrToShapeMap(elements[i]->BuildShape())[kShape];
            std::cout<<"input_shape_tmp= "<<input_shape_tmp<<std::endl;
            if (input_shape_tmp.size() != input_shape.size()) {
              MS_LOG(ERROR) << "All input shape size should be the same!";
            }
            for (size_t j = 0; j < input_shape.size(); ++j) {
              if (input_shape_tmp.at(j) != input_shape.at(j)) {
                MS_LOG(ERROR) << "All input shape should be the same!";
              }
            }
          }
      std::cout<<"---------走出for循环-------------- "<<std::endl;
      std::vector<int64_t> infer_shape = input_shape;
      (void)infer_shape.insert(infer_shape.begin() + GetValue<int64_t>(primitive->GetAttr(kAxis)), elements.size());
      std::cout<<"返回最终结果 infer_shape= "<<infer_shape<<std::endl;
      return std::make_shared<abstract::Shape>(infer_shape);
      }else{
        const uint32_t input_shapes = static_cast<uint32_t>(std::pow(max_length, 1.0 / shape_v[0]));
        std::vector<int64_t> output_shape;
        ShapeVector shape_min;
        ShapeVector shape_max;
        for (int i = 0; i < shape_v[0]; i++) {
          output_shape.push_back(abstract::Shape::SHP_ANY);
          shape_min.push_back(0);
          shape_max.push_back(input_shapes);
        }
        std::cout<<"进入了else"<<std::endl;
        std::cout<<"output_shape= "<<output_shape<<std::endl;
        return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
      }
  }else if(input_args[0]->isa<abstract::AbstractTuple>()){
      auto input_tuple=input_args[0]->cast<abstract::AbstractTuplePtr>();
      MS_EXCEPTION_IF_NULL(input_tuple);
      std::cout<<"input_tuple= "<<input_tuple<<std::endl;
      auto elements = input_tuple->elements();
      std::cout<<"----------------------------------- "<<std::endl;
      const int64_t kOneNum = 1;
      (void)CheckAndConvertUtils::CheckInteger("concat element num", SizeToLong(elements.size()), kGreaterEqual, kOneNum,
                                               primitive->name());
      auto element0 = elements[0]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(element0);
      auto shape_ptr = std::make_shared<abstract::Shape>(
        CheckAndConvertUtils::ConvertShapePtrToShapeMap(elements[1]->BuildShape())[kShape]);
      auto shape_v = shape_ptr->shape();
      std::cout<<"shape_ptr= "<<shape_ptr<<std::endl;
      std::cout<<"shape_v= "<<shape_v<<std::endl;
      std::cout<<"elements[0]->BuildValue()->isa<AnyValue>()="<<elements[0]->BuildValue()->isa<AnyValue>()<<std::endl;
      if (!elements[0]->BuildValue()->isa<AnyValue>() && !elements[0]->BuildValue()->isa<None>()) {
          auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(element0->BuildShape())[kShape];
          std::cout<<"input_shape= "<<input_shape<<std::endl;
          std::cout<<"input_shape.size= "<<input_shape.size()<<std::endl;
          for (size_t i = 1; i < elements.size(); ++i) {
            std::cout<<"-------------进入for循环,判断待stack的shape是否一致---------- "<<std::endl;
            auto input_shape_tmp = CheckAndConvertUtils::ConvertShapePtrToShapeMap(elements[i]->BuildShape())[kShape];
            std::cout<<"input_shape_tmp= "<<input_shape_tmp<<std::endl;
            if (input_shape_tmp.size() != input_shape.size()) {
              MS_LOG(ERROR) << "All input shape size should be the same!";
            }
            for (size_t j = 0; j < input_shape.size(); ++j) {
              if (input_shape_tmp.at(j) != input_shape.at(j)) {
                MS_LOG(ERROR) << "All input shape should be the same!";
              }
            }
          }
      std::cout<<"---------走出for循环-------------- "<<std::endl;
        std::vector<int64_t> infer_shape = input_shape;
      (void)infer_shape.insert(infer_shape.begin() + GetValue<int64_t>(primitive->GetAttr(kAxis)), elements.size());
      std::cout<<"返回最终结果 infer_shape= "<<infer_shape<<std::endl;
      return std::make_shared<abstract::Shape>(infer_shape);
      }else{
        const uint32_t input_shapes = static_cast<uint32_t>(std::pow(max_length, 1.0 / shape_v[0]));
        std::vector<int64_t> output_shape;
        ShapeVector shape_min;
        ShapeVector shape_max;
        for (int i = 0; i < shape_v[0]; i++) {
          output_shape.push_back(abstract::Shape::SHP_ANY);
          shape_min.push_back(0);
          shape_max.push_back(input_shapes);
        }
        std::cout<<"进入了else"<<std::endl;
        std::cout<<"output_shape= "<<output_shape<<std::endl;
        return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
      }


  }else{
    std::cout<<"既不是list也不是tuple，输出input_args[0]= "<<input_args[0]<<std::endl;
    return std::make_shared<abstract::Shape>();
  }
}

TypePtr StackInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args){
  if(input_args[0]->isa<abstract::AbstractList>()){
      auto input_tuple = input_args[0]->cast<abstract::AbstractListPtr>();
      MS_EXCEPTION_IF_NULL(input_tuple);
      auto elements = input_tuple->elements();
      const int64_t kOneNum = 1;
      (void)CheckAndConvertUtils::CheckInteger("concat element num", SizeToLong(elements.size()), kGreaterEqual, kOneNum,
                                                   primitive->name());
      auto element0 = elements[0]->cast<abstract::AbstractTensorPtr>();
       MS_EXCEPTION_IF_NULL(element0);
       auto infer_type0 = element0->BuildType();
       MS_EXCEPTION_IF_NULL(infer_type0);
       for (size_t i = 1; i < elements.size(); i++) {
          auto infer_typei=elements[i]->BuildType();
          MS_EXCEPTION_IF_NULL(infer_typei);
          if ( infer_typei == infer_type0) {
             MS_LOG(ERROR) << "All input should have the same data type!input[" << i
                            << "] data type = " << elements[i]->BuildType();
            }
          }
       return infer_type0;
  }else{
      auto input_tuple = input_args[0]->cast<abstract::AbstractTuplePtr>();
      MS_EXCEPTION_IF_NULL(input_tuple);
      auto elements = input_tuple->elements();
      const int64_t kOneNum = 1;
      (void)CheckAndConvertUtils::CheckInteger("concat element num", SizeToLong(elements.size()), kGreaterEqual, kOneNum,
                                                   primitive->name());
      auto element0 = elements[0]->cast<abstract::AbstractTensorPtr>();
       MS_EXCEPTION_IF_NULL(element0);
       auto infer_type0 = element0->BuildType();
       MS_EXCEPTION_IF_NULL(infer_type0);
       for (size_t i = 1; i < elements.size(); i++) {
          auto infer_typei=elements[i]->BuildType();
          MS_EXCEPTION_IF_NULL(infer_typei);
          if ( infer_typei == infer_type0) {
             MS_LOG(ERROR) << "All input should have the same data type!input[" << i
                            << "] data type = " << elements[i]->BuildType();
            }
          }
       return infer_type0;
  }
}
}  // namespace

void Stack::set_axis(const int64_t axis) { (void)AddAttr(kAxis, MakeValue(axis)); }

int64_t Stack::get_axis() const { return GetValue<int64_t>(GetAttr(kAxis)); }

void Stack::Init(const int64_t axis) { this->set_axis(axis); }

AbstractBasePtr StackInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(StackInfer(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(Stack, prim::kPrimStack, StackInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

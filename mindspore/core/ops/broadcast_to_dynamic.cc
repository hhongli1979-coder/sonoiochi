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

#include <set>
#include "ops/broadcast_to_dynamic.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr BroadcastToDynamicInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  //获取输入张量的shape
  auto input_ptr = CheckAndConvertUtils::GetTensorInputShape("BroadcastToDynamic", input_args, 0);
  auto input_shape = input_ptr->shape();
  auto input_min_shape = input_ptr->min_shape();
  auto input_max_shape = input_ptr->max_shape();
  std::cout<<"输入的input_shape是："<<input_shape<<std::endl
      <<" 输入的input_min_shape是："<<input_min_shape<<std::endl
      <<" 输入的input_max_shape是："<<input_max_shape<<std::endl;

  //获取目标shape
  auto target_ptr = CheckAndConvertUtils::GetTensorInputShape("BroadcastToDynamic", input_args, 1);
  auto shape_tensor = input_args[1]->cast<abstract::AbstractTensorPtr>();
  auto target_shape = shape_tensor->shape()->shape();
  std::cout<<"目标shape是："<<target_shape<<std::endl;

  //定义动态情况下输出shape组合
  ShapeVector out_shape = {};
  ShapeVector out_min_shape = {};
  ShapeVector out_max_shape = {};

  int64_t max_v;
  if(input_ptr->IsDynamic() && !target_ptr->IsDynamic()){
    std::cout<<"输入张量是动态的，并且目标张量不是动态的。此时不能广播"<<input_shape<<std::endl;
    MS_EXCEPTION(ValueError)<<"不支持广播！";
  }else if(!input_ptr->IsDynamic()&&target_ptr->IsDynamic()){
    std::cout<<"输入张量不是动态的，并且目标张量是动态的。此时可以广播"<<input_shape<<std::endl;
    max_v = *max_element(input_max_shape.begin(), input_max_shape.end());
    auto outer_dim_offset=target_shape.size()-input_shape.size();
      bool flag = true;
      if (target_shape.end() == find(target_shape.begin(), target_shape.end(), -1)) {
        flag = false;
      } else {
        flag = true;
      }
      if (flag) {
        for (size_t i = 0; i < target_shape.size(); i++) {
          if (target_shape[i] == -1) {
            if (i < outer_dim_offset) {
              MS_EXCEPTION(ValueError) << " -1 in init shape is in an incompatible "
                                          "location with given input tensor, -1 index in init shape: "
                                       << i << " but -1 can only be in index" << input_shape.size()
                                       << "onwards for this input.";
            }
            target_shape[i] = input_shape[i - outer_dim_offset];
          }
        }
      }
      auto x_shape_ptr = std::make_shared<abstract::Shape>(target_shape);
      (void)primitive->AddAttr("shape", MakeValue(target_shape));
      for (size_t i = 0; i < input_shape.size(); i++) {
        if (target_shape[i + outer_dim_offset] != input_shape[i] && input_shape[i] != 1) {
          MS_EXCEPTION(ValueError) << "Not support shapes for broadcast, x_shape: "
                                   << input_args[0]->BuildShape()->ToString()
                               << ", target shape: " << x_shape_ptr->ToString();
           }
      }

      out_shape.push_back(-1);
      out_min_shape.push_back(1);
      out_max_shape.push_back(max_v);
      std::cout<<"输出的output_shape是："<<out_shape<<std::endl
      <<" 输出的output_min_shape是："<<out_min_shape<<std::endl
      <<" 输出的output_max_shape是："<<out_max_shape<<std::endl;
      return std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape);

  }else if(input_ptr->IsDynamic()&&target_ptr->IsDynamic()){
    std::cout<<"输入张量是动态的，并且目标张量是动态的。此时可以广播"<<input_shape<<std::endl;
    max_v = *max_element(input_max_shape.begin(), input_max_shape.end());
    auto outer_dim_offset=target_shape.size()-input_shape.size();
      bool flag = true;
      if (target_shape.end() == find(target_shape.begin(), target_shape.end(), -1)) {
        flag = false;
      } else {
        flag = true;
      }
      if (flag) {
        for (size_t i = 0; i < target_shape.size(); i++) {
          if (target_shape[i] == -1) {
            if (i < outer_dim_offset) {
              MS_EXCEPTION(ValueError) << " -1 in init shape is in an incompatible "
                                          "location with given input tensor, -1 index in init shape: "
                                       << i << " but -1 can only be in index" << input_shape.size()
                                       << "onwards for this input.";
            }
            target_shape[i] = input_shape[i - outer_dim_offset];
          }
        }
      }
      auto x_shape_ptr = std::make_shared<abstract::Shape>(target_shape);
      (void)primitive->AddAttr("shape", MakeValue(target_shape));
      for (size_t i = 0; i < input_shape.size(); i++) {
        if (target_shape[i + outer_dim_offset] != input_shape[i] && (input_shape[i] != 1||input_shape[i] != -1)) {
          MS_EXCEPTION(ValueError) << "Not support shapes for broadcast, x_shape: "
                                   << input_args[0]->BuildShape()->ToString()
                               << ", target shape: " << x_shape_ptr->ToString();
           }
      }

      out_shape.push_back(-2);
      out_min_shape.push_back(1);
      out_max_shape.push_back(max_v);
      std::cout<<"输出的output_shape是："<<out_shape<<std::endl
      <<" 输出的output_min_shape是："<<out_min_shape<<std::endl
      <<" 输出的output_max_shape是："<<out_max_shape<<std::endl;
      return std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape);

  }else{
    std::cout<<"输入张量是静态的，并且目标张量也是静态的。此时可以广播"<<input_shape<<std::endl;
    auto outer_dim_offset=target_shape.size()-input_shape.size();
      bool flag = true;
      if (target_shape.end() == find(target_shape.begin(), target_shape.end(), -1)) {
        flag = false;
      } else {
        flag = true;
      }
      if (flag) {
        for (size_t i = 0; i < target_shape.size(); i++) {
          if (target_shape[i] == -1) {
            if (i < outer_dim_offset) {
              MS_EXCEPTION(ValueError) << " -1 in init shape is in an incompatible "
                                          "location with given input tensor, -1 index in init shape: "
                                       << i << " but -1 can only be in index" << input_shape.size()
                                       << "onwards for this input.";
            }
            target_shape[i] = input_shape[i - outer_dim_offset];
          }
        }
      }
      auto x_shape_ptr = std::make_shared<abstract::Shape>(target_shape);
      (void)primitive->AddAttr("shape", MakeValue(target_shape));
      for (size_t i = 0; i < input_shape.size(); i++) {
        if (target_shape[i + outer_dim_offset] != input_shape[i] && (input_shape[i] != 1||input_shape[i] != -1)) {
          MS_EXCEPTION(ValueError) << "Not support shapes for broadcast, x_shape: "
                                   << input_args[0]->BuildShape()->ToString()
                               << ", target shape: " << x_shape_ptr->ToString();
           }
      }
    return x_shape_ptr;
  }
  return {};
}

TypePtr BroadcastToDynamicInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_dtype = input_args[0]->BuildType()->cast<TensorTypePtr>();
  std::set<TypePtr> template_types = {kTensorType};
  (void)CheckAndConvertUtils::CheckSubClass("x_dtype", x_dtype, template_types, prim->name());
  return x_dtype->element();
}
}  // namespace

void BroadcastToDynamic::Init(const std::vector<int64_t> &shape) { set_shape(shape); }
void BroadcastToDynamic::set_shape(const std::vector<int64_t> &shape) {
  (void)CheckAndConvertUtils::CheckInteger(kShapeSize, SizeToLong(shape.size()), kGreaterThan, 0, name());
  (void)AddAttr(kShape, MakeValue(shape));
}

std::vector<int64_t> BroadcastToDynamic::get_shape() const {
  auto value_ptr = GetAttr(kShape);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
AbstractBasePtr BroadcastToDynamicInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(BroadcastToDynamicInferShape(primitive, input_args),
                                BroadcastToDynamicInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(BroadcastToDynamic, prim::kPrimBroadcastToDynamic, BroadcastToDynamicInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

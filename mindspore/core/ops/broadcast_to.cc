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
#include "ops/broadcast_to.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr BroadcastToInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  //获取输入张量的shape
  auto input_ptr = CheckAndConvertUtils::GetTensorInputShape("BroadcastTo", input_args, 0);
  auto input_shape = input_ptr->shape();
  auto input_min_shape = input_ptr->min_shape();
  auto input_max_shape = input_ptr->max_shape();
  std::cout<<"输入的input_shape是："<<input_shape<<std::endl
      <<" 输入的input_min_shape是："<<input_min_shape<<std::endl
      <<" 输入的input_max_shape是："<<input_max_shape<<std::endl;

  //获取目标shape
  auto targetPtr = input_args[1]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(targetPtr);
  auto targetValuePtr = targetPtr->BuildValue();
  MS_EXCEPTION_IF_NULL(targetValuePtr);
  auto targetTensor = targetValuePtr->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(targetTensor);
  auto targetData = reinterpret_cast<int *>(targetTensor->data_c());
  std::vector<int64_t> target_shape;
  target_shape.push_back(static_cast<int64_t>(*(targetData)));
  targetData=targetData+1;
  target_shape.push_back(static_cast<int64_t>(*(targetData)));
  std::cout<<"目标shape是："<<target_shape<<", "<<target_shape[0]<<","<<target_shape[1]<<std::endl;

  //定义动态情况下输出shape组合
  ShapeVector out_shape = {};
  ShapeVector out_min_shape = {};
  ShapeVector out_max_shape = {};

  if(input_ptr->IsDynamic()){
    std::cout<<"输入张量是动态的"<<input_shape<<std::endl;
    MS_EXCEPTION(ValueError)<<"不支持广播！";
  }else{
    std::cout<<"输入张量是静态的"<<input_shape<<std::endl;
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

TypePtr BroadcastToInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_dtype = input_args[0]->BuildType()->cast<TensorTypePtr>();
  std::set<TypePtr> template_types = {kTensorType};
  (void)CheckAndConvertUtils::CheckSubClass("x_dtype", x_dtype, template_types, prim->name());
  return x_dtype->element();
}
}  // namespace

void BroadcastTo::Init(const std::vector<int64_t> &shape) { set_shape(shape); }
void BroadcastTo::set_shape(const std::vector<int64_t> &shape) {
  (void)CheckAndConvertUtils::CheckInteger(kShapeSize, SizeToLong(shape.size()), kGreaterThan, 0, name());
  (void)AddAttr(kShape, MakeValue(shape));
}

std::vector<int64_t> BroadcastTo::get_shape() const {
  auto value_ptr = GetAttr(kShape);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
AbstractBasePtr BroadcastToInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(BroadcastToInferShape(primitive, input_args),
                                BroadcastToInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(BroadcastTo, prim::kPrimBroadcastTo, BroadcastToInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

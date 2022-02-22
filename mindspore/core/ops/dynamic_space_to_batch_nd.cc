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
#include "ops/dynamic_space_to_batch_nd.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
//  static int64_t runtimes=1;
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_nums=3;
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("The length of input ", SizeToLong(input_args.size()), kEqual, input_nums, prim_name);
  auto shape_ptr=CheckAndConvertUtils::GetTensorInputShape(prim_name,input_args,0);
//  if(!shape_ptr->IsDynamic()){
//     throw std::runtime_error("非动态为负");
//  }

  auto block_shape_ptr=CheckAndConvertUtils::GetTensorInputShape(prim_name,input_args,1);
  auto paddings_ptr=CheckAndConvertUtils::GetTensorInputShape(prim_name,input_args,2);
  MS_EXCEPTION_IF_NULL(shape_ptr);
  MS_EXCEPTION_IF_NULL(block_shape_ptr);
  MS_EXCEPTION_IF_NULL(paddings_ptr);
  auto x_shape=shape_ptr->shape();
  auto x_min_shape=shape_ptr->min_shape();
  auto x_max_shape=shape_ptr->max_shape();

//  if(shape_ptr->IsDynamic()||block_shape_ptr->IsDynamic()||paddings_ptr->IsDynamic()){
//      return std::make_shared<abstract::Shape>(x_shape,x_min_shape,x_max_shape);
//  }
if(shape_ptr->IsDynamic()){
  std::cout<<"shape_ptr为dynamic"<<std::endl;
}if(block_shape_ptr->IsDynamic()){
  std::cout<<"block_shape_ptr为dynamic"<<std::endl;
}if(paddings_ptr->IsDynamic()){
  std::cout<<"paddings_ptr为dynamic"<<std::endl;
}

  auto block_shape_value=input_args[1]->BuildValue();
  auto paddings_value=input_args[2]->BuildValue();
  MS_EXCEPTION_IF_NULL(paddings_value);
  std::vector<std::vector<int64_t>> paddings;
  std::vector<int64_t> block_shape;
  auto block_shape_list = CheckAndConvertUtils::CheckTensorIntValue("block_shape", block_shape_value, prim_name);
  if(block_shape_list.size()==1){
    block_shape={block_shape_list[0],block_shape_list[0]};
  }else{
    block_shape={block_shape_list[0],block_shape_list[1]};
  }
  auto paddings_list = CheckAndConvertUtils::CheckTensorIntValue("paddings", paddings_value, prim_name);
  paddings={{paddings_list[0],paddings_list[1]},{paddings_list[2],paddings_list[3]}};
  std::cout<<"使用CheckTensorIntValue获取到的paddings为"<<paddings<<std::endl;

  const int64_t x_rank = 4;
  (void)CheckAndConvertUtils::CheckInteger("x rank", SizeToLong(x_shape.size()), kEqual, x_rank, prim_name);
  std::vector<int64_t> out_shape=x_shape;
  std::vector<int64_t> out_min_shape=x_min_shape;
  std::vector<int64_t> out_max_shape=x_max_shape;
//if(runtimes==3){
//  throw std::runtime_error("非动态为负");
//  }
//  runtimes++;
  int64_t block_shape_prod = 1;
  const size_t offset = 2;
  size_t size = block_shape.size();
  for (size_t i = 0; i < size; i++) {
    int64_t padded = out_shape[i + offset] + paddings[i][0] + paddings[i][1];
    if (padded % block_shape[i] != 0) {
      MS_EXCEPTION(ValueError) << prim_name << " padded[" << i << "]" << padded << "should be divisible by block_shape["
                               << i << "] " << block_shape[i];
    }
    out_shape[i + offset] = int64_t(floor(padded / static_cast<float>(block_shape[i])));
    out_min_shape[i + offset] = int64_t(floor(padded / static_cast<float>(block_shape[i])));
    out_max_shape[i + offset] = int64_t(floor(padded / static_cast<float>(block_shape[i])));
    block_shape_prod = block_shape_prod * block_shape[i];
  }

  out_shape[0] = out_shape[0]<=0?out_shape[0]:out_shape[0] * block_shape_prod;
  out_min_shape[0] = out_min_shape[0] * block_shape_prod;
  out_max_shape[0] = out_max_shape[0] * block_shape_prod;
  std::cout<<"block_shape为"<<block_shape<<std::endl;
  std::cout<<"paddings为"<<paddings<<std::endl;
  std::cout<<"input_shape为"<<x_shape<<std::endl;
  std::cout<<"input_min_shape为"<<x_min_shape<<std::endl;
  std::cout<<"input_max_shape为"<<x_max_shape<<std::endl;
  std::cout<<"output_shape"<<out_shape<<std::endl;
  std::cout<<"output_min_shape"<<out_min_shape<<std::endl;
  std::cout<<"output_max_shape"<<out_max_shape<<std::endl;

  return std::make_shared<abstract::Shape>(out_shape,out_min_shape,out_max_shape);
  }

TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
const std::set<TypePtr> valid_types = {
           kFloat16, kFloat32
    };
    std::map<std::string, TypePtr> types;
    (void)types.emplace("x", input_args[0]->BuildType());
    return CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());

}

}  // namespace


AbstractBasePtr DynamicSpaceToBatchNDInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
//  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
//                                                    InferShape(primitive, input_args)->shape());
    return abstract::MakeAbstract(InferShape(primitive, input_args), InferType(primitive, input_args));
}


REGISTER_PRIMITIVE_EVAL_IMPL(DynamicSpaceToBatchND,prim::kPrimDynamicSpaceToBatchND,DynamicSpaceToBatchNDInfer,nullptr,true);
}  // namespace ops
}  // namespace mindspore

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
#include "ops/ragged_tensor_to_sparse.h"
#include <functional>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <numeric>
#include <set>
#include "ops/primitive_c.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/abstract_value.h"
#include "abstract/ops/primitive_infer_map.h"
#include "ops/op_utils.h"
#include <iostream>
namespace mindspore{
namespace ops{
namespace{
abstract::TupleShapePtr  RaggedTensorToSparseInferShape(const PrimitivePtr &primitive,
                                                          const std::vector<abstract::AbstractBasePtr> &input_args){
  MS_EXCEPTION_IF_NULL(primitive);
  std::cout << "infershape start" << std::endl;
  auto rt_nested_splits = input_args[kInputIndex0]->isa<abstract::AbstractTuple>()
                          ? input_args[kInputIndex0]->cast<abstract::AbstractTuplePtr>()->elements()
                          : input_args[kInputIndex0]->cast<abstract::AbstractListPtr>()->elements();
  MS_EXCEPTION_IF_NULL(primitive->GetAttr("RAGGED_RANK"));
  auto ragged_rank = GetValue<int64_t>(primitive->GetAttr("RAGGED_RANK"));
  if (ragged_rank < 1) {
    MS_EXCEPTION(ValueError) << "the num of the first input list must be greater than 0,but got" << ragged_rank;
  }
  //--values shape
  auto rt_dense_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto rt_dense_values_shape_dim = rt_dense_values_shape.size();
  if (rt_dense_values_shape_dim == 0) {
    MS_EXCEPTION(ValueError) << "The rank of input_values must not be less than 1, but got 0.";
  }
  auto rt_dense_values_size = std::accumulate(rt_dense_values_shape.begin(), rt_dense_values_shape.end(), 1, std::multiplies{});
  ShapeVector sparse_values_shape = {};
  sparse_values_shape.push_back(rt_dense_values_size);
  //--indices shape
  auto rank = rt_nested_splits.size();  
  ShapeVector sparse_indices_shape = {};
  sparse_indices_shape.push_back(rt_dense_values_size);
  sparse_indices_shape.push_back(static_cast<int64_t>(rank + rt_dense_values_shape_dim));
  //--shape shape
  ShapeVector sparse_dense_shape_shape = {};
  sparse_dense_shape_shape.push_back(static_cast<int64_t>(rank + rt_dense_values_shape_dim));

  abstract::ShapePtr sparse_indices_shape_ptr = std::make_shared<abstract::Shape>(sparse_indices_shape);
  abstract::ShapePtr sparse_values_shape_ptr = std::make_shared<abstract::Shape>(sparse_values_shape);
  abstract::ShapePtr sparse_dense_shape_shape_ptr = std::make_shared<abstract::Shape>(sparse_dense_shape_shape);
  return (std::make_shared<abstract::TupleShape>(
        std::vector<abstract::BaseShapePtr>{sparse_indices_shape_ptr, sparse_values_shape_ptr, sparse_dense_shape_shape_ptr}));
} 
// 4. 匿名空间内定义算子输出Type推理函数。
TuplePtr RaggedTensorToSparseInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const std::set<TypePtr> rt_dense_values_valid_types = {kBool, kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kFloat16, kFloat32, kFloat64};
  auto sparse_indices_type_ptr = kInt64;
  
  auto sparse_values_type_ptr = CheckAndConvertUtils::CheckTensorTypeValid("rt_dense_values", input_args[kInputIndex1]->BuildType(), rt_dense_values_valid_types, prim_name);
  auto sparse_dense_values_type_ptr = kInt64;
  return std::make_shared<Tuple>(std::vector<TypePtr>{sparse_indices_type_ptr, sparse_values_type_ptr, sparse_dense_values_type_ptr}); 
}
}// namespace
 AbstractBasePtr RaggedTensorToSparseInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infershape = RaggedTensorToSparseInferShape(primitive, input_args);
  auto infertype = RaggedTensorToSparseInferType(primitive, input_args);
  std::cout << "cc finish" << std::endl;
  return abstract::MakeAbstract(infershape, infertype);
}
// 5. 宏定义 MIND_API_OPERATOR_IMPL用于注册算子继承关系，REGISTER_PRIMITIVE_EVAL_IMPL 用于注册算子推理函数
MIND_API_OPERATOR_IMPL(RaggedTensorToSparse, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(RaggedTensorToSparse, prim::kPrimRaggedTensorToSparse, RaggedTensorToSparseInfer, nullptr, true);
}//namespace ops
}//namespace mindspore

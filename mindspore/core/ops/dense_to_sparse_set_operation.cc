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

#include "ops/dense_to_sparse_set_operation.h"

#include <algorithm>
#include <set>
#include<string.h>
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr DenseToSparseSetOperationInferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 4;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, kInputNum, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x1_shape_ptr = input_args[0]->BuildShape();
  auto x2_indices_shape_ptr = input_args[1]->BuildShape();
  auto x2_values_shape_ptr = input_args[2]->BuildShape();
  auto x2_shape_shape_ptr = input_args[3]->BuildShape();
  auto x1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x1_shape_ptr)[kShape];
  auto x2_indice_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2_indices_shape_ptr)[kShape];
  auto x2_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2_values_shape_ptr)[kShape];
  auto x2_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2_shape_shape_ptr)[kShape];
  auto set_operation = GetValue<string>(primitive->GetAttr("set_operation"));
  //auto set_operation = "union";
  // auto x1_shape_value = GetValue<int64_t>(x1_shape);
  // int64_t x1_size= 0;
  // for (int64 i=0;i<SizeToLong(x1_shape.size);i++){
  //   x1_size *= x1_shape_value[i]
  auto x1_elements = input_args[0]->isa<abstract::AbstractTuple>()
                    ? input_args[0]->cast<abstract::AbstractTuplePtr>()->elements()
                    : input_args[0]->cast<abstract::AbstractListPtr>()->elements();
  auto x1_size = SizeToLong(x1_elements.size());
  auto x2_values_elements = input_args[2]->isa<abstract::AbstractTuple>()
                    ? input_args[2]->cast<abstract::AbstractTuplePtr>()->elements()
                    : input_args[2]->cast<abstract::AbstractListPtr>()->elements();
  auto x2_values_size = SizeToLong(x2_values_elements.size());
  // Args x2_indice must be 2D tensor, x2_values and x2_shape must be 1D tensor
  const int64_t tensor2d_num = 2;
  const int64_t tensor1d_num = 1;
  (void)CheckAndConvertUtils::CheckInteger("size of x2_indice_shape", x2_indice_shape.size(), kEqual, tensor2d_num, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("size of x2_values_shape", x2_values_shape.size(), kEqual, tensor1d_num, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("size of x2_shape_shape", x2_shape_shape.size(), kEqual, tensor1d_num, prim_name);

  // Dimension of x1 must be equal or greater than 1
  (void)CheckAndConvertUtils::CheckInteger("dimension of x1", SizeToLong(x1_shape.size()), kGreaterEqual, tensor1d_num, prim_name);
  // x2_value shape must be equal to the first dimension of x2_indices
  CheckAndConvertUtils::Check("x2_value shape", x2_values_shape[0], kEqual, x2_indice_shape[0], prim_name);

  //y_indices shape infer
  ShapeVector y_indices_shape = {};
  ShapeVector y_indices_min_shape = {};
  ShapeVector y_indices_max_shape = {};
  y_indices_shape.push_back(-1);
  y_indices_shape.push_back(SizeToLong(x1_shape.size()));
  string union_str = "union";
  if (strcmp(set_operation.c_str(),union_str.c_str())==0){
    y_indices_min_shape.push_back(x1_size);
    y_indices_max_shape.push_back(x1_size+x2_values_size);
  }
  else{
    y_indices_min_shape.push_back(0);
    if (x1_size>x2_values_size){
      y_indices_max_shape.push_back(x1_size);
    }
    else{
      y_indices_max_shape.push_back(x2_values_size);
    }
  }
  y_indices_min_shape.push_back(SizeToLong(x1_shape.size()));
  y_indices_max_shape.push_back(SizeToLong(x1_shape.size()));

  auto y_indices_shape_ptr = std::make_shared<abstract::Shape>(y_indices_shape, y_indices_min_shape, y_indices_max_shape);

  //y_values shape infer
  ShapeVector y_values_shape = {};
  ShapeVector y_values_min_shape = {};
  ShapeVector y_values_max_shape = {};
  y_values_shape.push_back(-1);
  if (strcmp(set_operation.c_str(),union_str.c_str())==0){
    y_values_min_shape.push_back(x1_size);
    y_values_max_shape.push_back(x1_size+x2_values_size);
  }
  else{
    y_values_min_shape.push_back(0);
    if (x1_size > x2_values_size){
      y_values_max_shape.push_back(x1_size);
    }
    else{
      y_values_max_shape.push_back(x2_values_size);
    }
  }
  auto y_values_shape_ptr = std::make_shared<abstract::Shape>(y_values_shape, y_values_min_shape, y_values_max_shape);
  
  //y_shape shape infer
  ShapeVector y_shape_shape = {};
  ShapeVector y_shape_min_shape = {};
  ShapeVector y_shape_max_shape = {};
  y_shape_shape.push_back(SizeToLong(x1_shape.size()));
  auto y_shape_shape_ptr = std::make_shared<abstract::Shape>(y_shape_shape, y_shape_min_shape, y_shape_max_shape);


  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{y_indices_shape_ptr, y_values_shape_ptr, y_shape_shape_ptr});
}

TuplePtr DenseToSparseSetOperationInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, 4, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x1_type = input_args[0]->BuildType();
  auto x2_indices_type = input_args[1]->BuildType();
  auto x2_values_type = input_args[2]->BuildType();
  auto x2_shape_type = input_args[3]->BuildType();
//   auto grad_type = input_args[4]->BuildType();
//   auto indices_type = input_args[5]->BuildType();
  const std::set<TypePtr> valid_types = {kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kString};
  // Args x2_values must have the same type as x1
  std::map<std::string, TypePtr> args;
  (void)args.insert({"x1", x1_type});
  (void)args.insert({"x2_values", x2_values_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
  const std::set<TypePtr> valid_types1 = {kInt64};
  // Args x2_indices、x2_shape  type int64
  std::map<std::string, TypePtr> args1;
  (void)args1.insert({"x2_indices", x2_indices_type});
  (void)args1.insert({"x2_shape", x2_shape_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args1, valid_types1, prim_name);

  return std::make_shared<Tuple>(std::vector<TypePtr>{kInt64, x1_type, kInt64});
}
}  // namespace

AbstractBasePtr DenseToSparseSetOperationInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  return abstract::MakeAbstract(DenseToSparseSetOperationInferShape(primitive, input_args),
                                DenseToSparseSetOperationInferType(primitive, input_args));
}

REGISTER_PRIMITIVE_EVAL_IMPL(DenseToSparseSetOperation, prim::kPrimDenseToSparseSetOperation, DenseToSparseSetOperationInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

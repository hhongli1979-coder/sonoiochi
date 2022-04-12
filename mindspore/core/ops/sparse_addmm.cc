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
#include <set>
#include <vector>
#include <memory>
#include "ops/sparse_addmm.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
using namespace std;
namespace  mindspore{
namespace ops{
  bool checkType(string name, TypePtr dtype, set<TypePtr> vtypes, const PrimitivePtr &primitive){
    map<string, TypePtr> types;
    (void)types.emplace(name, dtype);
    try{
      (void)CheckAndConvertUtils::CheckTensorTypeSame(types, vtypes, primitive->name());
    }catch(...){
      return false;
    }
    return true;
  }
  abstract::ShapePtr SparseAddmmInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
    auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
    auto values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
    auto shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
    auto x2_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
    auto x3_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[4]->BuildShape())[kShape];
    auto alpha_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[5]->BuildShape())[kShape];
    auto beta_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[6]->BuildShape())[kShape];

    if(indices_shape.size() != 2){
      MS_LOG(EXCEPTION) << "indices_shape must have only 2 dimensions.";
    }
    if(indices_shape[1] != 2){
      MS_LOG(EXCEPTION) << "indices_shape must be n x 2.";
    }
    if(values_shape.size() != 1){
      MS_LOG(EXCEPTION) << "values_shape must have only 1 dimension.";
    }
    if(shape_shape.size() != 1){
      MS_LOG(EXCEPTION) << "shape_value of sparse_tensor must have only 1 dimension.";
    }
    if(shape_shape[0] != 2){
      MS_LOG(EXCEPTION) << "shape of sparse tensor must be m x n.";
    }
    if(x2_shape.size() != 2){
      MS_LOG(EXCEPTION) << "x2 must be a dense MATRIX.";
    }
    if(x3_shape.size() != 2){
      MS_LOG(EXCEPTION) << "x3 must be a dense MATRIX.";
    }
    if(alpha_shape.size() != 1){
      MS_LOG(EXCEPTION) << "alpha must have only 1 dimension.";
    }
    if(beta_shape.size() != 1){
      MS_LOG(EXCEPTION) << "beta must have only 1 dimension.";
    }

    return std::make_shared<abstract::Shape>(x3_shape);
  }
  TypePtr SparseAddmmInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
    if (std::any_of(input_args.begin(), input_args.end(), [](AbstractBasePtr arg) { return arg == nullptr; })) {
      MS_LOG(EXCEPTION) << "nullptr";
    }
    std::map<std::string, TypePtr> types;
    std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kInt32, kInt64, kComplex64, kComplex128};
    TypePtr indices_type = input_args[0]->BuildType();
    TypePtr values_type = input_args[1]->BuildType();
    TypePtr shape_type = input_args[2]->BuildType();
    TypePtr x2_type = input_args[3]->BuildType();
    TypePtr x3_type = input_args[4]->BuildType();
    TypePtr alpha_type = input_args[5]->BuildType();
    TypePtr beta_type = input_args[6]->BuildType();

    (void)types.emplace("x1_values", values_type);
    (void)types.emplace("x2", x2_type);
    (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, primitive->name());
    
    if(!checkType("indices_type", indices_type, {kInt64, kInt32}, primitive)){
      MS_LOG(EXCEPTION) << "indices type must be int32 or int64.";
    }
    if(!checkType("shape_type", shape_type, {kInt64, kInt32}, primitive)){
      MS_LOG(EXCEPTION) << "shape type must be int32 or int64.";
    }
    auto x2_tensor_type = x2_type->cast<TensorTypePtr>();
    auto x2_element = x2_tensor_type->element();
    MS_EXCEPTION_IF_NULL(x2_element);
    if(checkType("values_type", values_type, {x2_element}, primitive)){
      return x2_element;
    }
    MS_LOG(EXCEPTION) << "values type is different from x2 type.";

    auto x3_tensor_type = x3_type->cast<TensorTypePtr>();
    auto x3_element = x3_tensor_type->element();
    MS_EXCEPTION_IF_NULL(x3_element);
    if(checkType("values_type", values_type, {x3_element}, primitive)){
      return x3_element;
    }

    MS_LOG(EXCEPTION) << "values type is different from x3 type.";
    auto alpha_tensor_type = alpha_type->cast<TensorTypePtr>();
    auto alpha_element = alpha_tensor_type->element();
    MS_EXCEPTION_IF_NULL(alpha_element);
    if(checkType("values_type", values_type, {alpha_element}, primitive)){
      return alpha_element;
    }

    MS_LOG(EXCEPTION) << "values type is different from alpha type.";
    auto beta_tensor_type = beta_type->cast<TensorTypePtr>();
    auto beta_element = beta_tensor_type->element();
    MS_EXCEPTION_IF_NULL(beta_element);
    if(checkType("values_type", values_type, {beta_element}, primitive)){
      return beta_element;
    }

    MS_LOG(EXCEPTION) << "values type is different from beta type.";
  }
  MIND_API_BASE_IMPL(SparseAddmm, PrimitiveC, BaseOperator);
  AbstractBasePtr SparseAddmmInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();
    const int64_t input_num = 7;
    (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
    for (const auto &item : input_args) {
      MS_EXCEPTION_IF_NULL(item);
    }
    // infer shape
    auto shape_ = SparseAddmmInferShape(primitive, input_args);
    // infer type
    auto type_ = SparseAddmmInferType(primitive, input_args);
    return std::make_shared<abstract::AbstractTensor>(type_, shape_);
  }
REGISTER_PRIMITIVE_EVAL_IMPL(SparseAddmm, prim::kPrimSparseAddmm, SparseAddmmInfer, nullptr, true);
}
}

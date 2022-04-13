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
#include "ops/sparse_fill_empty_rows.h"
 
#include <set>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
// v1.0
/*
MIND_API_BASE_IMPL(SparseFillEmptyRows, PrimitiveC, BaseOperator);
REGISTER_PRIMITIVE_C(kNameSparseFillEmptyRows, SparseFillEmptyRows);
*/
// v2.0
///*
namespace {
void CheckSparseFillEmptyRowsInputs(const std::vector<AbstractBasePtr> &input_args, const std::string &op_name) {
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           op_name); 
  auto indices = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 0);
  auto values = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 1);
  auto dense_shape = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 2);
  auto default_value = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 3);
  
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(indices->BuildShape())[kShape];
  auto values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(values->BuildShape())[kShape];
  auto dense_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(dense_shape->BuildShape())[kShape];
  auto default_value_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(default_value->BuildShape())[kShape];
  
  const int64_t indice_size = 2;
  const int64_t values_size = 1;
  const int64_t dense_shape_size = 1;
  const int64_t default_value_size = 0;

  (void)CheckAndConvertUtils::CheckInteger("indices rank", SizeToLong(indices_shape.size()), kEqual, indice_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("values rank", SizeToLong(values_shape.size()), kEqual, values_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("dense_shape rank", SizeToLong(dense_shape_shape.size()), kEqual, dense_shape_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("default_value rank", SizeToLong(default_value_shape.size()), kEqual, default_value_size, op_name);

  if (indices_shape[0] != values_shape[0]) {
    MS_EXCEPTION(ValueError) << "For SparseFillEmptyRows the indices size must equal to values first dimension size "
                             << values_shape[0] << ", but got " << indices_shape[0];
  }
}
    
abstract::TupleShapePtr SparseFillEmptyRowsInferShape(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) {
                                                  
  auto op_name = primitive->name();
  CheckSparseFillEmptyRowsInputs(input_args, op_name);
  auto indice_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  abstract::ShapePtr output_indices_shape;
  abstract::ShapePtr output_values_shape;
  abstract::ShapePtr output_empty_row_indicator_shape;
  abstract::ShapePtr output_reverse_index_map_shape;

  //int64_t shape_zero = 10000;
  
  auto max_length_ptr = primitive->GetAttr("max_length");
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  auto input_shape = input_args[2]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input_shape);
  auto input_shape_value_ptr = input_shape->BuildValue();
  MS_EXCEPTION_IF_NULL(input_shape_value_ptr);
  auto input_shape_tensor = input_shape_value_ptr->cast<tensor::TensorPtr>();
  //MS_EXCEPTION_IF_NULL(input_shape_tensor);
  
  auto input_type = input_args[2]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  auto input_type_id = input_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(input_type_id);
  auto input_type_element = input_type_id->element();
  MS_EXCEPTION_IF_NULL(input_type_element);
  auto shape_zero = 1;
  if (!input_args[2]->BuildValue()->isa<AnyValue>() && !input_args[2]->BuildValue()->isa<None>()){
    if (input_type_element->type_id() == kNumberTypeInt32) {
      auto input_shape_ptr = reinterpret_cast<int32_t *>(input_shape_tensor->data_c());
      MS_EXCEPTION_IF_NULL(input_shape_ptr);
      shape_zero = input_shape_ptr[0];
    }
    else if (input_type_element->type_id() == kNumberTypeInt64){
      auto input_shape_ptr = reinterpret_cast<int64_t *>(input_shape_tensor->data_c());
      MS_EXCEPTION_IF_NULL(input_shape_ptr);
      shape_zero = input_shape_ptr[0];
    }
    if (shape_zero > max_length) {
      MS_EXCEPTION(ValueError) << "The number of 0 axis of output must be less than max length: " << max_length
                               << ", but got " << shape_zero
                               << "! The shape of  output should be reduced or max_length should be increased";
    }
  } else{
    shape_zero = max_length;
  }

  ShapeVector out_indices_shape = {-1,indice_shape[1]};
  ShapeVector out_values_shape = {-1};
  //ShapeVector out_empty_row_indicator_shape = {max_rows};
  ShapeVector out_reverse_index_map_shape = {-1};
  ShapeVector min_out_indices_shape = {};
  ShapeVector max_out_indices_shape = {};
  ShapeVector min_out_values_shape = {};
  ShapeVector max_out_values_shape = {};
  //ShapeVector min_out_empty_row_indicator_shape = {};
  //ShapeVector max_out_empty_row_indicator_shape = {};
  ShapeVector min_out_reverse_index_map_shape = {};
  ShapeVector max_out_reverse_index_map_shape = {};

  /*
  if (shape_zero > max_length) {
    MS_EXCEPTION(ValueError) << "The number of 0 axis of output must be less than max length: " << max_length
                             << ", but got " << shape_zero
                             << "! The shape of  output should be reduced or max_length should be increased";
                             
    out_indices_shape = {indice_shape[0],indice_shape[1]};
    out_values_shape = {indice_shape[0]};
    ShapeVector out_empty_row_indicator_shape = {0};
    out_reverse_index_map_shape = {0};
    output_indices_shape = std::make_shared<abstract::Shape>(out_indices_shape);
    output_values_shape = std::make_shared<abstract::Shape>(out_values_shape);
    output_empty_row_indicator_shape = std::make_shared<abstract::Shape>(out_empty_row_indicator_shape);
    output_reverse_index_map_shape = std::make_shared<abstract::Shape>(out_reverse_index_map_shape);
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{output_indices_shape, output_values_shape, output_empty_row_indicator_shape, output_reverse_index_map_shape});
  
  }*/

  ShapeVector out_empty_row_indicator_shape = {shape_zero};
  min_out_indices_shape.push_back(indice_shape[0]);
  min_out_indices_shape.push_back(indice_shape[1]);
  min_out_values_shape.push_back(indice_shape[0]);
  min_out_reverse_index_map_shape.push_back(0);

  max_out_indices_shape.push_back(indice_shape[0] + shape_zero);
  max_out_indices_shape.push_back(indice_shape[1]);
  max_out_values_shape.push_back(indice_shape[0] + shape_zero);
  max_out_reverse_index_map_shape.push_back(shape_zero);

  output_indices_shape = std::make_shared<abstract::Shape>(out_indices_shape,min_out_indices_shape,max_out_indices_shape);
  output_values_shape = std::make_shared<abstract::Shape>(out_values_shape,min_out_values_shape,max_out_values_shape);
  output_empty_row_indicator_shape = std::make_shared<abstract::Shape>(out_empty_row_indicator_shape);
  output_reverse_index_map_shape = std::make_shared<abstract::Shape>(out_reverse_index_map_shape,min_out_reverse_index_map_shape,max_out_reverse_index_map_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{output_indices_shape, output_values_shape, output_empty_row_indicator_shape, output_reverse_index_map_shape});
}

TypePtr SparseFillEmptyRowsInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args){
  auto op_name = primitive->name();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", input_args[0]->BuildType(), {kInt64},
                                                   op_name);
  auto type = CheckAndConvertUtils::CheckTensorTypeValid("values", input_args[1]->BuildType(), common_valid_types,
                                                   op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("dense_shape", input_args[2]->BuildType(), {kInt64},
                                                   op_name);
  auto type2 = CheckAndConvertUtils::CheckTensorTypeValid("default_value", input_args[3]->BuildType(), common_valid_types,
                                                   op_name);
   //if (type != type2){
   //  MS_EXCEPTION(ValueError) << "For SparseFillEmptyRows input value type must be same but got "
   //                            << type << " and " << type2;
   //}
  return std::make_shared<Tuple>(std::vector<TypePtr>{kInt64, type, kBool, kInt64});
}
}  // namespace

MIND_API_BASE_IMPL(SparseFillEmptyRows, PrimitiveC, BaseOperator);
AbstractBasePtr SparseFillEmptyRowsInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  return abstract::MakeAbstract(SparseFillEmptyRowsInferShape(primitive, input_args),
                                SparseFillEmptyRowsInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseFillEmptyRows, prim::kPrimSparseFillEmptyRows, SparseFillEmptyRowsInfer, nullptr, true);
//*/
}  // namespace ops
}  // namespace mindspore


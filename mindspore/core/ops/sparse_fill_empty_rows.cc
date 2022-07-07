// /**
//  * Copyright 2022 Huawei Technologies Co., Ltd
//  *
//  * Licensed under the Apache License, Version 2.0 (the "License");
//  * you may not use this file except in compliance with the License.
//  * You may obtain a copy of the License at
//  *
//  * http://www.apache.org/licenses/LICENSE-2.0
//  *
//  * Unless required by applicable law or agreed to in writing, software
//  * distributed under the License is distributed on an "AS IS" BASIS,
//  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  * See the License for the specific language governing permissions and
//  * limitations under the License.
//  */

// #include <set>
// #include <map>
// #include <string>
// #include <vector>

// #include "ops/sparse_fill_empty_rows.h"
// #include "ops/op_utils.h"
// #include "utils/check_convert_utils.h"
// #include "mindapi/src/helper.h"

// namespace mindspore {
// namespace ops {
// TuplePtr SparseFillEmptyRowsInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
//   auto indices_type = input_args[kInputIndex0]->BuildType();
//   auto values_type = input_args[kInputIndex1]->BuildType();
//   auto dense_shape_type = input_args[kInputIndex2]->BuildType();
//   auto default_value_type = input_args[kInputIndex3]->BuildType();
//   MS_EXCEPTION_IF_NULL(indices_type);
//   MS_EXCEPTION_IF_NULL(values_type);
//   MS_EXCEPTION_IF_NULL(dense_shape_type);
//   MS_EXCEPTION_IF_NULL(default_value_type);
//   (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", indices_type, {kInt64}, prim->name());
//   (void)CheckAndConvertUtils::CheckTensorTypeValid("dense_shape", dense_shape_type, {kInt64}, prim->name());
//   auto type = CheckAndConvertUtils::CheckTensorTypeValid("values", values_type,
//                                                          common_valid_types_with_complex_and_bool, prim->name());
//   (void)CheckAndConvertUtils::CheckTensorTypeValid("default_value", default_value_type,
//                                                    common_valid_types_with_complex_and_bool, prim->name());
//   (void)CheckAndConvertUtils::CheckTensorTypeSame({{"values", values_type}, {"default_value", default_value_type}},
//                                                   common_valid_types_with_complex_and_bool, prim->name());
//   std::vector<TypePtr> type_tuple;
//   type_tuple.push_back(std::make_shared<TensorType>(kInt64));
//   type_tuple.push_back(type);
//   type_tuple.push_back(std::make_shared<TensorType>(kBool));
//   type_tuple.push_back(std::make_shared<TensorType>(kInt64));
//   return std::make_shared<Tuple>(type_tuple);
// }

// abstract::TupleShapePtr SparseFillEmptyRowsInferShape(const PrimitivePtr &prim,
//                                                       const std::vector<AbstractBasePtr> &input_args) {
//   MS_EXCEPTION_IF_NULL(prim);
//   constexpr size_t number_one = 1;
//   constexpr size_t number_two = 2;
//   auto prim_name = prim->name();
//   auto Input0_shape = input_args[kInputIndex0]->BuildShape();
//   auto input1_shape = input_args[kInputIndex1]->BuildShape();
//   auto input2_shape = input_args[kInputIndex2]->BuildShape();
//   auto input3_shape = input_args[kInputIndex3]->BuildShape();
//   auto indices_shape_vec = CheckAndConvertUtils::ConvertShapePtrToShapeMap(Input0_shape)[kShape];
//   auto values_shape_vec = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input1_shape)[kShape];
//   auto dense_shape_vec = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input2_shape)[kShape];
//   auto default_value_vec = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input3_shape)[kShape];
//   if (!IsDynamicRank(indices_shape_vec)) {
//     (void)CheckAndConvertUtils::CheckInteger("dim of 'values'", SizeToLong(values_shape_vec.size()), kEqual,
//     number_one,
//                                              prim_name);
//   }
//   if (!IsDynamicRank(values_shape_vec)) {
//     (void)CheckAndConvertUtils::CheckInteger("dim of 'indices'", SizeToLong(indices_shape_vec.size()), kEqual,
//                                              number_two, prim_name);
//   }
//   if (!IsDynamicRank(dense_shape_vec)) {
//     (void)CheckAndConvertUtils::CheckInteger("dim of 'dense_shape_'", SizeToLong(dense_shape_vec.size()), kEqual,
//                                              number_one, prim_name);
//   }
//   if (!IsDynamicRank(default_value_vec)) {
//     (void)CheckAndConvertUtils::CheckInteger("dim of 'default_value'", SizeToLong(default_value_vec.size()), kEqual,
//     0,
//                                              prim_name);
//   }
//   std::vector<abstract::BaseShapePtr> shape_tuple;
//   if (!input_args[number_two]->BuildValue()->isa<AnyValue>() && !input_args[number_two]->BuildValue()->isa<None>()) {
//     auto dense_shape_shape = input_args[2]->cast<abstract::AbstractTensorPtr>();
//     MS_EXCEPTION_IF_NULL(dense_shape_shape);
//     auto dense_shape_value_ptr = dense_shape_shape->BuildValue();
//     auto dense_shape_tensor = dense_shape_value_ptr->cast<tensor::TensorPtr>();
//     auto dense_shape_ptr = reinterpret_cast<int64_t *>(dense_shape_tensor->data_c());
//     ShapeVector output_indice_shape;
//     ShapeVector output_values_shape;
//     if (indices_shape_vec[0] < 0) {
//       output_indice_shape = {indices_shape_vec[0], number_two};
//       output_values_shape = {indices_shape_vec[0]};
//     } else {
//       output_indice_shape = {dense_shape_ptr[0] + indices_shape_vec[0], number_two};
//       output_values_shape = {dense_shape_ptr[0] + indices_shape_vec[0]};
//     }
//     ShapeVector output_map_shape = {indices_shape_vec[0]};
//     ShapeVector output_row_indicator_shape = {dense_shape_ptr[0]};
//     shape_tuple.push_back(std::make_shared<abstract::Shape>(output_indice_shape));
//     shape_tuple.push_back(std::make_shared<abstract::Shape>(output_values_shape));
//     shape_tuple.push_back(std::make_shared<abstract::Shape>(output_row_indicator_shape));
//     shape_tuple.push_back(std::make_shared<abstract::Shape>(output_map_shape));
//   } else {
//     ShapeVector output_indice_shape = {-2};
//     ShapeVector output_values_shape = {-2};
//     ShapeVector output_map_shape = {-2};
//     ShapeVector output_row_indicator_shape = {-2};
//     ShapeVector minoutput_indice_shape = {1};
//     ShapeVector minoutput_values_shape = {1};
//     ShapeVector minoutput_map_shape = {1};
//     ShapeVector minoutput_row_indicator_shape = {1};
//     ShapeVector maxoutput_indice_shape = {1};
//     ShapeVector maxoutput_values_shape = {1};
//     ShapeVector maxoutput_map_shape = {1};
//     ShapeVector maxoutput_row_indicator_shape = {1};
//     shape_tuple.push_back(
//       std::make_shared<abstract::Shape>(output_indice_shape, minoutput_indice_shape, maxoutput_indice_shape));
//     shape_tuple.push_back(
//       std::make_shared<abstract::Shape>(output_values_shape, minoutput_values_shape, maxoutput_values_shape));
//     shape_tuple.push_back(std::make_shared<abstract::Shape>(output_row_indicator_shape,
//     minoutput_row_indicator_shape,
//                                                             maxoutput_row_indicator_shape));
//     shape_tuple.push_back(
//       std::make_shared<abstract::Shape>(output_map_shape, minoutput_map_shape, maxoutput_map_shape));
//   }
//   return std::make_shared<abstract::TupleShape>(shape_tuple);
// }

// abstract::AbstractBasePtr SparseFillEmptyRowsInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr
// &primitive,
//                                                    const std::vector<abstract::AbstractBasePtr> &input_args) {
//   MS_EXCEPTION_IF_NULL(primitive);
//   constexpr int inputs_num = 4;
//   CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, inputs_num, primitive->name());
//   auto infer_type = SparseFillEmptyRowsInferType(primitive, input_args);
//   auto infer_shape = SparseFillEmptyRowsInferShape(primitive, input_args);
//   return abstract::MakeAbstract(infer_shape, infer_type);
// }
// MIND_API_OPERATOR_IMPL(SparseFillEmptyRows, BaseOperator);
// REGISTER_PRIMITIVE_EVAL_IMPL(SparseFillEmptyRows, prim::kPrimSparseFillEmptyRows, SparseFillEmptyRowsInfer, nullptr,
//                              true);
// }  // namespace ops
// }  // namespace mindspore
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
#include "ops/sparse_fill_empty_rows.h"

#include <set>
#include <string>
#include <map>
#include <vector>
#include <memory>
#include <algorithm>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
void CheckSparseFillEmptyRowsInputs(const std::vector<AbstractBasePtr> &input_args, const std::string &op_name) {
  auto indices = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 0);
  auto values = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 1);
  auto dense_shape = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 2);
  auto default_value = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 3);

  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(indices->BuildShape())[kShape];
  auto values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(values->BuildShape())[kShape];
  auto dense_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(dense_shape->BuildShape())[kShape];
  auto default_value_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(default_value->BuildShape())[kShape];

  const int64_t indice_size = 2;
  const int64_t indice_last_dim = 2;
  const int64_t values_size = 1;
  const int64_t dense_shape_size = 1;
  const int64_t default_value_size = 0;

  (void)CheckAndConvertUtils::CheckInteger("indices rank", SizeToLong(indices_shape.size()), kEqual, indice_size,
                                           op_name);
  (void)CheckAndConvertUtils::CheckInteger("values rank", SizeToLong(values_shape.size()), kEqual, values_size,
                                           op_name);
  (void)CheckAndConvertUtils::CheckInteger("dense_shape rank", SizeToLong(dense_shape_shape.size()), kEqual,
                                           dense_shape_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("default_value rank", SizeToLong(default_value_shape.size()), kEqual,
                                           default_value_size, op_name);
  if (indices_shape[1] != indice_last_dim) {
    MS_EXCEPTION(ValueError) << "For SparseFillEmptyRows, "
                             << "the last dim of the indices must be 2, but got " << indices_shape[1];
  }
  if (indices_shape[0] != values_shape[0]) {
    MS_EXCEPTION(ValueError) << "For SparseFillEmptyRows, "
                             << "the indices size must be equal to values first dimension size " << values_shape[0]
                             << ", but got " << indices_shape[0];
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

  auto input_shape = input_args[2]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input_shape);
  auto input_shape_value_ptr = input_shape->BuildValue();
  MS_EXCEPTION_IF_NULL(input_shape_value_ptr);

  auto input_type = input_args[2]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  auto input_type_id = input_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(input_type_id);
  auto input_type_element = input_type_id->element();
  MS_EXCEPTION_IF_NULL(input_type_element);
  auto shape_zero = 1;
  if (!input_args[kInputIndex2]->BuildValue()->isa<AnyValue>() &&
      !input_args[kInputIndex2]->BuildValue()->isa<None>()) {
    auto input_shape_value_ptr_tensor =
      CheckAndConvertUtils::CheckTensorIntValue("x_dense_shape", input_shape_value_ptr, op_name);
    shape_zero = input_shape_value_ptr_tensor[0];
  }
  ShapeVector out_indices_shape = {-1, 2};
  ShapeVector out_values_shape = {-1};
  ShapeVector out_reverse_index_map_shape = {indice_shape[0]};
  ShapeVector min_out_indices_shape = {};
  ShapeVector max_out_indices_shape = {};
  ShapeVector min_out_values_shape = {};
  ShapeVector max_out_values_shape = {};
  ShapeVector out_empty_row_indicator_shape = {shape_zero};

  min_out_indices_shape.push_back(indice_shape[0]);
  min_out_indices_shape.push_back(indice_shape[1]);
  min_out_values_shape.push_back(indice_shape[0]);

  max_out_indices_shape.push_back(indice_shape[0] + shape_zero);
  max_out_indices_shape.push_back(indice_shape[1]);
  max_out_values_shape.push_back(indice_shape[0] + shape_zero);

  output_indices_shape =
    std::make_shared<abstract::Shape>(out_indices_shape, min_out_indices_shape, max_out_indices_shape);
  output_values_shape = std::make_shared<abstract::Shape>(out_values_shape, min_out_values_shape, max_out_values_shape);
  output_empty_row_indicator_shape = std::make_shared<abstract::Shape>(out_empty_row_indicator_shape);
  output_reverse_index_map_shape = std::make_shared<abstract::Shape>(out_reverse_index_map_shape);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{
    output_indices_shape, output_values_shape, output_empty_row_indicator_shape, output_reverse_index_map_shape});
}

TypePtr SparseFillEmptyRowsInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  const std::set<TypePtr> common_valid_types_with_bool_and_complex = {
    kInt8,   kInt16,   kInt32,   kInt64,   kUInt8, kUInt16,    kUInt32,
    kUInt64, kFloat16, kFloat32, kFloat64, kBool,  kComplex64, kComplex128};
  auto indices_type = input_args[kInputIndex0]->BuildType();
  auto values_type = input_args[kInputIndex1]->BuildType();
  auto dense_shape_type = input_args[kInputIndex2]->BuildType();
  auto default_value_type = input_args[kInputIndex3]->BuildType();
  std::map<std::string, TypePtr> types;
  (void)types.emplace("values", values_type);
  (void)types.emplace("default_value", default_value_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, common_valid_types_with_bool_and_complex, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", indices_type, {kInt64}, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("dense_shape", dense_shape_type, {kInt64}, op_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{std::make_shared<TensorType>(kInt64), values_type,
                                                      std::make_shared<TensorType>(kBool),
                                                      std::make_shared<TensorType>(kInt64)});
}
}  // namespace

MIND_API_OPERATOR_IMPL(SparseFillEmptyRows, BaseOperator);
AbstractBasePtr SparseFillEmptyRowsInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNum, primitive->name());
  auto infer_type = SparseFillEmptyRowsInferType(primitive, input_args);
  auto infer_shape = SparseFillEmptyRowsInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_HOST_DEPENDS(kNameSparseFillEmptyRows, {2});
REGISTER_PRIMITIVE_EVAL_IMPL(SparseFillEmptyRows, prim::kPrimSparseFillEmptyRows, SparseFillEmptyRowsInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore

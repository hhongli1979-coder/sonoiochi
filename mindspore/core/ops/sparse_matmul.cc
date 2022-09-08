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
#include "ops/sparse_matmul.h"
#include <set>
#include <string>
#include <utility>
#include <map>
#include "abstract/ops/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
bool checkMatMulType(std::string name, TypePtr dtype, std::set<TypePtr> vtypes, const PrimitivePtr &primitive) {
  std::map<std::string, TypePtr> types;
  (void)types.emplace(name, dtype);
  try {
    (void)CheckAndConvertUtils::CheckTensorTypeSame(types, vtypes, primitive->name());
  } catch (...) {
    return false;
  }
  return true;
}

bool checkMatMulContainer(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                          std::string *info) {
  if (!input_args[kInputIndex2]->isa<abstract::AbstractTensor>() &&
      !input_args[kInputIndex2]->isa<abstract::AbstractTuple>()) {
    *info = ", the input sparse_shape only support tensor or tuple!";
    return false;
  }
  if (!input_args[kInputIndex0]->isa<abstract::AbstractTensor>()) {
    *info = ", the input indices only support tensor!";
    return false;
  }
  if (!input_args[kInputIndex1]->isa<abstract::AbstractTensor>()) {
    *info = ", the input values only support tensor!";
    return false;
  }
  if (!input_args[kInputIndex3]->isa<abstract::AbstractTensor>()) {
    *info = ", the input dense only support tensor!";
    return false;
  }
  return true;
}

abstract::ShapePtr SparseMatMulInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  const size_t kIndex0 = 0;
  const size_t kIndex1 = 1;
  const size_t kIndex2 = 2;
  const size_t kDimensionTwo = 2;
  const size_t kDimensionOne = 1;
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto dense_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto input_y = input_args[kInputIndex2];
  auto y_value = input_y->BuildValue();
  std::string info;
  if (!checkMatMulContainer(primitive, input_args, &info)) {
    MS_EXCEPTION(TypeError) << "For " << prim_name << info;
  }
  if (input_y->isa<abstract::AbstractTuple>()) {
    int64_t shape_len = static_cast<int64_t>(GetValue<std::vector<int64_t>>(y_value).size());
    shape_shape = std::vector<int64_t>{shape_len};
  }
  if (indices_shape.size() != kDimensionTwo) {
    MS_LOG(ValueError) << "For '" << prim_name << "', the input indices should have rank 2, but got "
                      << indices_shape.size() << ".";
  }
  if (LongToSize(indices_shape[kIndex1]) != kDimensionTwo) {
    MS_LOG(ValueError) << "For '" << prim_name << "', the 2nd dimension of indices should be 2, but got "
                      << indices_shape[kIndex1] << ".";
  }
  if (values_shape.size() != kDimensionOne) {
    MS_LOG(ValueError) << "For '" << prim_name << "', the input values should have rank 1, but got "
                      << values_shape.size() << ".";
  }
  if (values_shape[kIndex0] != indices_shape[kIndex0]) {
    MS_LOG(ValueError) << "For '" << prim_name << "', the input values' length is different from indices' first "
                      << "dimension";
  }
  if (shape_shape.size() != kDimensionOne) {
    MS_LOG(ValueError) << "For '" << prim_name << "', the sparse_shape should have rank 1, but got "
                      << shape_shape.size() << ".";
  }
  if (LongToSize(shape_shape[kIndex0]) != kDimensionTwo) {
    MS_LOG(ValueError) << "For '" << prim_name << "', the 1st dimension of sparse_shape should be 2, but got "
                      << shape_shape[kIndex0] << ".";
  }
  if (dense_shape.size() != kDimensionTwo) {
    MS_LOG(ValueError) << "For '" << prim_name << "', the shape of input dense should be [2], but got ["
                      << dense_shape.size() << "].";
  }


  if (!input_args[kIndex2]->BuildValue()->isa<AnyValue>() && !input_args[kIndex2]->BuildValue()->isa<None>()) {
    auto x1_shape_value = input_args[kIndex2]->BuildValue();
    MS_EXCEPTION_IF_NULL(x1_shape_value);
    auto x1_shape_tensor = x1_shape_value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(x1_shape_tensor);
    auto output_shape_type = input_args[kIndex2]->BuildType();
    MS_EXCEPTION_IF_NULL(output_shape_type);
    auto output_shape_type_id = output_shape_type->cast<TensorTypePtr>();
    MS_EXCEPTION_IF_NULL(output_shape_type_id);
    auto output_shape_type_element = output_shape_type_id->element();
    MS_EXCEPTION_IF_NULL(output_shape_type_element);
    int64_t x1_row, x1_col, x2_col;
    if (output_shape_type_element->type_id() == kNumberTypeInt64) {
      auto x1_shape_data = static_cast<int64_t *>(x1_shape_tensor->data_c());
      x1_row = x1_shape_data[kIndex0];
      x1_col = x1_shape_data[kIndex1];
      x2_col = dense_shape[kIndex1];
    } else {
      auto x1_shape_data = static_cast<int32_t *>(x1_shape_tensor->data_c());
      x1_row = static_cast<int64_t>(x1_shape_data[kIndex0]);
      x1_col = static_cast<int64_t>(x1_shape_data[kIndex1]);
      x2_col = dense_shape[kIndex1];
    }
    if (x1_row <= 0 || x1_col <= 0) {
      MS_LOG(ValueError) << "For '" << prim_name << "', the input sparse_shape should equal or greater than, but got "
                        << "("  <<  x1_row  <<  "," <<  x1_col  <<  ")" << ".";
    }

    int64_t y_row = x1_row, y_col = x2_col;
    std::vector<int64_t> y_shape{y_row, y_col};
    return std::make_shared<abstract::Shape>(y_shape);
  } else {
    std::vector<int64_t> y_shape{abstract::Shape::SHP_ANY, abstract::Shape::SHP_ANY};
    return std::make_shared<abstract::Shape>(y_shape);
  }
}

TypePtr SparseMatMulInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](AbstractBasePtr arg) { return arg == nullptr; })) {
    MS_LOG(ValueError) << "nullptr";
  }
  std::map<std::string, TypePtr> types;
  std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kUInt8, kUInt16, kUInt32,
                                   kUInt64,  kInt8,    kInt16,   kInt32, kInt64};
  TypePtr indices_type = input_args[kInputIndex0]->BuildType();
  TypePtr values_type = input_args[kInputIndex1]->BuildType();
  TypePtr shape_type = input_args[kInputIndex2]->BuildType();
  TypePtr dense_type = input_args[kInputIndex3]->BuildType();
  auto x1_shape = input_args[kInputIndex2];
  (void)types.emplace("values", values_type);
  (void)types.emplace("dense", dense_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, primitive->name());
  if (!checkMatMulType("indices", indices_type, {kInt64, kInt32}, primitive)) {
    MS_LOG(TypeError) << "For '" << primitive->name() << "', the input indices "
                      << "data type should be int32 or int64.";
  }
  if (!x1_shape->isa<abstract::AbstractTuple>() && !checkMatMulType("shape_type", shape_type, {kInt64, kInt32}, primitive)) {
    MS_LOG(TypeError) << "For '" << primitive->name() << "', the input shape "
                      << "data type should be int32 or int64.";
  }
  auto dense_tensor_type = dense_type->cast<TensorTypePtr>();
  auto dense_element = dense_tensor_type->element();
  MS_EXCEPTION_IF_NULL(dense_element);
  return dense_element;
}

MIND_API_OPERATOR_IMPL(SparseMatMul, BaseOperator);
AbstractBasePtr SparseMatMulInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto type = SparseMatMulInferType(primitive, input_args);
  auto shape = SparseMatMulInferShape(primitive, input_args);
  return std::make_shared<abstract::AbstractTensor>(type, shape);
}
REGISTER_HOST_DEPENDS(kNameSparseMatMul, {2});
REGISTER_PRIMITIVE_EVAL_IMPL(SparseMatMul, prim::kPrimSparseMatMul, SparseMatMulInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

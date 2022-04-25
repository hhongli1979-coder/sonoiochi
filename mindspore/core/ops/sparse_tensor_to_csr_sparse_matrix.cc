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

#include <set>
#include <map>
#include <string>
#include <vector>
#include <memory>

#include "ops/sparse_tensor_to_csr_sparse_matrix.h"
#include "abstract/dshape.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t kIndicesRank = 2;
const int64_t kDefalutRank = 2;
const int64_t kBatchRank = 3;
const int64_t nZero = 0;
const int64_t nOne = 1;
const int64_t nTwo = 2;
TuplePtr SparseTensorToCSRSparseMatrixInferType(const PrimitivePtr &prim,
                                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto x_indices_type = input_args[kInputIndex0]->BuildType();
  auto x_values_type = input_args[kInputIndex1]->BuildType();
  auto x_dense_shape_type = input_args[kInputIndex2]->BuildType();
  const std::set<TypePtr> common_valid_types = {kFloat32, kFloat64, kComplex64, kComplex128};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x_indices", x_indices_type, {kInt32, kInt64}, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x_values", x_values_type, common_valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x_dense_shape", x_dense_shape_type, {kInt32, kInt64}, prim->name());
  std::vector<TypePtr> types_list = {input_args[kInputIndex2]->BuildType(), input_args[kInputIndex0]->BuildType(),
                                     input_args[kInputIndex0]->BuildType(), input_args[kInputIndex0]->BuildType(),
                                     input_args[kInputIndex1]->BuildType()};
  return std::make_shared<Tuple>(types_list);
}

abstract::TupleShapePtr SparseTensorToCSRSparseMatrixInferShape(const PrimitivePtr &primitive,
                                                                const std::vector<AbstractBasePtr> &input_args) {
  auto max_length_ptr = primitive->GetAttr("max_length");
  const int64_t max_length = GetValue<int64_t>(max_length_ptr);
  std::vector<int64_t> x_dense_shape_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  const int64_t rank_x = x_dense_shape_shape[nZero];
  if (rank_x != kDefalutRank && rank_x != kBatchRank) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', the input x_dense_shape should "
                             << "have rank 2 or 3, but got " << rank_x << ".";
  }
  auto prim_name = primitive->name();
  auto x_indices_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto x_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  const int64_t x_indices_rank = x_indices_shape.size();
  const int64_t x_values_rank = x_values_shape.size();
  const int64_t x_dense_shape_rank = x_dense_shape_shape.size();
  if (x_indices_rank != kIndicesRank || x_values_rank != nOne || x_dense_shape_rank != nOne) {
    MS_EXCEPTION(ValueError) << "For SparseTensorToCSRSparseMatrix, input x_indices should be a 2-D tensor"
                             << ", input x_values and x_dense_shape should be a 1-D tensor"
                             << ", while dim0 = " << x_indices_shape.size() << ", dim1 = " << x_values_shape.size()
                             << ", dim2 = " << x_dense_shape_shape.size();
  }
  if (x_indices_shape[nZero] != x_values_shape[nZero]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", first dimsize of `x_indices` and first dimsize of `x_values` should be the same"
                             << ", while x_indices_shape[0] is " << x_indices_shape[nZero] << ", x_values_shape[0] is "
                             << x_values_shape[nZero];
  }
  if (x_indices_shape[nOne] != x_dense_shape_shape[nZero]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", second dimsize of `x_indices` and first dimsize of "
                             << "`x_dense_shape` should be the same, while x_indices_shape[1] is "
                             << x_indices_shape[nOne] << ", x_dense_shape_shape[0] is " << x_dense_shape_shape[nZero];
  }
  auto y_dense_shape_shape = input_args[kInputIndex2]->BuildShape();
  abstract::ShapePtr y_dense_shape_shape_list = y_dense_shape_shape->cast<abstract::ShapePtr>();
  auto y_col_indices_shape = input_args[kInputIndex1]->BuildShape();
  abstract::ShapePtr y_col_indices_shape_list = y_col_indices_shape->cast<abstract::ShapePtr>();
  auto y_values_shape = input_args[kInputIndex1]->BuildShape();
  abstract::ShapePtr y_values_shape_list = y_values_shape->cast<abstract::ShapePtr>();
  abstract::ShapePtr y_batch_pointers_shape_list;
  abstract::ShapePtr y_row_pointers_shape_list;
  if (rank_x == kBatchRank) {
    if (input_args[kInputIndex2]->isa<abstract::AbstractTensor>() &&
        !input_args[kInputIndex2]->BuildValue()->isa<AnyValue>() &&
        !input_args[kInputIndex2]->BuildValue()->isa<None>()) {
      auto dense_shape = input_args[kInputIndex2]->cast<abstract::AbstractTensorPtr>();
      auto dense_shape_ptr = dense_shape->BuildValue();
      auto dense_shape_ptr_tensor =
        CheckAndConvertUtils::CheckTensorIntValue("dense_shape_ptr", dense_shape_ptr, prim_name);
      ShapeVector y_batch_pointers_shape;
      y_batch_pointers_shape.push_back(dense_shape_ptr_tensor[nZero] + 1);
      ShapeVector y_row_pointers_shape;
      y_row_pointers_shape.push_back(dense_shape_ptr_tensor[nOne] * dense_shape_ptr_tensor[nZero] +
                                     dense_shape_ptr_tensor[nZero]);
      if (y_batch_pointers_shape[0] > max_length || y_row_pointers_shape[0] > max_length) {
        MS_EXCEPTION(ValueError) << "The length of output tensor must be less than max length: " << max_length;
      }
      y_batch_pointers_shape_list = std::make_shared<abstract::Shape>(y_batch_pointers_shape);
      y_row_pointers_shape_list = std::make_shared<abstract::Shape>(y_row_pointers_shape);
    } else {
      ShapeVector y_batch_pointers_shape = {abstract::Shape::SHP_ANY};
      ShapeVector y_batch_pointers_min_shape = {nTwo};
      ShapeVector y_batch_pointers_max_shape = {max_length};
      ShapeVector y_row_pointers_shape = {abstract::Shape::SHP_ANY};
      ShapeVector y_row_pointers_min_shape = {nTwo};
      ShapeVector y_row_pointers_max_shape = {max_length};
      y_batch_pointers_shape_list = std::make_shared<abstract::Shape>(
        y_batch_pointers_shape, y_batch_pointers_min_shape, y_batch_pointers_max_shape);
      y_row_pointers_shape_list =
        std::make_shared<abstract::Shape>(y_row_pointers_shape, y_row_pointers_min_shape, y_row_pointers_max_shape);
    }
  }
  if (rank_x == kDefalutRank) {
    ShapeVector y_batch_pointers_shape{nTwo};
    y_batch_pointers_shape_list = std::make_shared<abstract::Shape>(y_batch_pointers_shape);
    if (input_args[kInputIndex2]->isa<abstract::AbstractTensor>() &&
        !input_args[kInputIndex2]->BuildValue()->isa<AnyValue>() &&
        !input_args[kInputIndex2]->BuildValue()->isa<None>()) {
      auto dense_shape = input_args[kInputIndex2]->cast<abstract::AbstractTensorPtr>();
      auto dense_shape_ptr = dense_shape->BuildValue();
      auto dense_shape_ptr_tensor =
        CheckAndConvertUtils::CheckTensorIntValue("dense_shape_ptr", dense_shape_ptr, prim_name);
      ShapeVector y_row_pointers_shape;
      y_row_pointers_shape.push_back(dense_shape_ptr_tensor[nZero] + nOne);
      y_row_pointers_shape_list = std::make_shared<abstract::Shape>(y_row_pointers_shape);
    } else {
      ShapeVector y_row_pointers_shape = {abstract::Shape::SHP_ANY};
      ShapeVector y_row_pointers_min_shape = {nTwo};
      ShapeVector y_row_pointers_max_shape = {max_length};
      y_row_pointers_shape_list =
        std::make_shared<abstract::Shape>(y_row_pointers_shape, y_row_pointers_min_shape, y_row_pointers_max_shape);
    }
  }
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{y_dense_shape_shape_list, y_batch_pointers_shape_list,
                                        y_row_pointers_shape_list, y_col_indices_shape_list, y_values_shape_list});
}
}  // namespace

MIND_API_OPERATOR_IMPL(SparseTensorToCSRSparseMatrix, BaseOperator);
AbstractBasePtr SparseTensorToCSRSparseMatrixInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = SparseTensorToCSRSparseMatrixInferType(primitive, input_args);
  auto infer_shape = SparseTensorToCSRSparseMatrixInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseTensorToCSRSparseMatrix, prim::kPrimSparseTensorToCSRSparseMatrix,
                             SparseTensorToCSRSparseMatrixInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

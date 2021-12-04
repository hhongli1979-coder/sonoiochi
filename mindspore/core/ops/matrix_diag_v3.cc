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

#include <string>
#include <algorithm>
#include <memory>
#include <map>
#include <set>
#include <vector>
#include "ops/matrix_diag_v3.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t MAX_LEN = 100;
abstract::ShapePtr MatrixDiagV3InferShape(const PrimitivePtr &primitive,
const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  //get shape and check rank
  auto k_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto row_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto col_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  auto k_rank = SizeToLong(k_shape.size());
  auto row_rank = SizeToLong(row_shape.size());
  auto col_rank = SizeToLong(col_shape.size());
  CheckAndConvertUtils::CheckInteger("row_rank", row_rank, kEqual, 1, prim_name);
  CheckAndConvertUtils::CheckInteger("col_rank", col_rank, kEqual, 1, prim_name);
  CheckAndConvertUtils::CheckInRange<int64_t>("k_rank", k_rank, kIncludeBoth, {1, 2}, prim_name);

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto rank = x_shape.size();
  CheckAndConvertUtils::CheckInteger("x_rank", SizeToLong(rank), kGreaterEqual, 1, prim_name);

  if (input_args[1]->isa<abstract::AbstractTensor>()) {
    if(input_args[1]->BuildValue()->isa<tensor::Tensor>()){
      //get k val
      auto k = input_args[1]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(k);
      auto k_value_ptr = k->BuildValue();
      MS_EXCEPTION_IF_NULL(k_value_ptr);
      auto k_tensor = k_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(k_tensor);
      auto k_val = reinterpret_cast<int *>(k_tensor->data_c());
      int k_val_size =
        std::accumulate(k_tensor->shape().begin(), k_tensor->shape().end(), 1, std::multiplies<int>());
      CheckAndConvertUtils::CheckInRange<int64_t>("k_size", k_val_size, kIncludeBoth, {1, 2}, prim_name);

      //get row val
      auto row = input_args[2]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(row);
      auto row_value_ptr = row->BuildValue();
      MS_EXCEPTION_IF_NULL(row_value_ptr);
      auto row_tensor = row_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(row_tensor);
      auto row_ptr = reinterpret_cast<int *>(row_tensor->data_c());
      int64_t row_val = static_cast<int64_t>(*row_ptr);

      //get col val
      auto col = input_args[3]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(col);
      auto col_value_ptr = col->BuildValue();
      MS_EXCEPTION_IF_NULL(col_value_ptr);
      auto col_tensor = col_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(col_tensor);
      auto col_ptr = reinterpret_cast<int *>(col_tensor->data_c());
      int64_t col_val = static_cast<int64_t>(*col_ptr);

      //calculate out_shape
      std::vector<int64_t> out_shape;
      std::vector<int64_t> infer_shape_min;
      std::vector<int64_t> infer_shape_max;
      int64_t max_diag_len = x_shape[rank - 1];
      int64_t min_num_rows = max_diag_len;
      int64_t min_num_cols = max_diag_len;
      if(k_val_size == 1 || k_val[0] == k_val[1])
      {
        min_num_rows = max_diag_len - std::min(k_val[0], 0);
        min_num_cols = max_diag_len + std::max(k_val[0], 0);
        (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-1);
        (void)infer_shape_max.insert(infer_shape_max.end(), x_shape.begin(), x_shape.end()-1);
        for (size_t i = 0; i < rank + 1; i++) {
          infer_shape_min.push_back(0);
        }
      } else {
        if(!(k_val[0] <= k_val[1])){
          MS_EXCEPTION(ValueError) << "For " << prim_name <<", k[0] must not be greater than k[1].";
        }
        int64_t num_diags = k_val[1] - k_val[0] + 1;
        CheckAndConvertUtils::CheckInteger("x_rank", SizeToLong(rank), kGreaterEqual, 2, prim_name);
        if(x_shape[rank - 2] != num_diags){
          MS_EXCEPTION(ValueError) << "For " << prim_name <<", The input x_shape[-2] doesn't match with k value.";
        }
        min_num_rows = max_diag_len - std::min(k_val[1], 0);
        min_num_cols = max_diag_len + std::max(k_val[0], 0);
        (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-2);
        (void)infer_shape_max.insert(infer_shape_max.end(), x_shape.begin(), x_shape.end()-2);
        for (size_t i = 0; i < rank; i++) {
          infer_shape_min.push_back(0);
        }
      }

      if (row_val != -1 && row_val < min_num_rows) {
        MS_EXCEPTION(ValueError) << "For " << prim_name <<", The number of rows is too small.";
      }
      if (col_val != -1 && col_val < min_num_cols) {
        MS_EXCEPTION(ValueError) << "For " << prim_name <<", The number of columns is too small.";
      }
      // If both num_rows and num_cols are unknown, assume that output is square.
      // Otherwise, use smallest possible values.
      if (row_val == -1 && col_val == -1) {
	    row_val = std::max(min_num_rows, min_num_cols);
	    col_val = row_val;
      }
      else if (row_val == -1) {
	    row_val = min_num_rows;
      }
      else if (col_val == -1) {
	    col_val = min_num_cols;
      }
      if (row_val != min_num_rows && col_val != min_num_cols) {
        MS_EXCEPTION(ValueError) << "For " << prim_name <<", The number of rows or columns is not consistent with "
		                            "the specified d_lower, d_upper, and x(diagonal).";
      }

      if(k_val_size == 1 || k_val[0] == k_val[1])
      {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row_val, col_val}, prim_name);
      } else {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row_val, col_val}, prim_name);
        CheckAndConvertUtils::CheckInRange<int64_t>("k[1]", k_val[1], kIncludeNeither, {-row_val, col_val}, prim_name);
      }
      out_shape.push_back(row_val);
      out_shape.push_back(col_val);
      infer_shape_max.push_back(row_val);
      infer_shape_max.push_back(col_val);
      return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
    }

    std::vector<int64_t> out_shape;
    std::vector<int64_t> infer_shape_min;
    std::vector<int64_t> infer_shape_max;
    for (size_t i = 0; i < rank; i++) {
      infer_shape_min.push_back(0);
    }
    (void)infer_shape_max.insert(infer_shape_max.end(), x_shape.begin(), x_shape.end()-2);
    (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-2);
    infer_shape_min.push_back(-2);
    out_shape.push_back(-1);
    out_shape.push_back(-1);
    out_shape.push_back(-2);
    infer_shape_max.push_back(MAX_LEN);
    infer_shape_max.push_back(MAX_LEN);
    infer_shape_max.push_back(MAX_LEN);
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
  MS_EXCEPTION(TypeError) << "For " << prim_name << ", input k must be tensor.";
}

TypePtr MatrixDiagV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();

  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 3);
  auto padding_value = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 4);

  (void)abstract::CheckDtypeSame(prim_name, x, padding_value);
  auto x_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_type);
  if (!x_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s "
                            << " input must be tensor type but got " << x_type->ToString();
  }

  std::map<std::string, TypePtr> k_type;
  const std::set<TypePtr> valid_type = {kInt32};
  (void)k_type.emplace("k_type", input_args[1]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(k_type, valid_type, prim_name);

  std::map<std::string, TypePtr> row_type;
  (void)row_type.emplace("row_type", input_args[2]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(row_type, valid_type, prim_name);

  std::map<std::string, TypePtr> col_type;
  (void)col_type.emplace("col_type", input_args[3]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(col_type, valid_type, prim_name);

  return x_type;
}

}  // namespace


AbstractBasePtr MatrixDiagV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 5;
  (void)CheckAndConvertUtils::CheckInteger("input size",
  SizeToLong(input_args.size()), kEqual, input_num, primitive->name());
  for(const auto &item : input_args)
  {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = MatrixDiagV3InferType(primitive, input_args);
  auto infer_shape = MatrixDiagV3InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);

  }
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixDiagV3, prim::kPrimMatrixDiagV3,MatrixDiagV3Infer,nullptr,true);
}  // namespace ops
}  // namespace mindspore

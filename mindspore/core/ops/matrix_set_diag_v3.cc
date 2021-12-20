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
#include "ops/matrix_set_diag_v3.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
namespace {
const size_t num2 = 2;
abstract::ShapePtr MatrixSetDiagV3InferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const int64_t check_num1 = 1;
  const int64_t check_num2 = 2;

  auto k_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[num2]->BuildShape())[kShape];
  auto k_rank = SizeToLong(k_shape.size());
  CheckAndConvertUtils::CheckInRange<int64_t>("k_rank", k_rank, kIncludeBoth, {check_num1, check_num2}, prim_name);

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto rank = SizeToLong(x_shape.size());
  CheckAndConvertUtils::CheckInteger("x_rank", rank, kGreaterEqual, check_num2, prim_name);

  auto diagonal_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto diagonal_rank = diagonal_shape.size();

  if (input_args[num2]->isa<abstract::AbstractTensor>()) {
    if (input_args[num2]->BuildValue()->isa<tensor::Tensor>()) {
      int64_t row = x_shape[rank - check_num2];
      int64_t col = x_shape[rank - 1];

      auto k = input_args[num2]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(k);
      auto k_value_ptr = k->BuildValue();
      MS_EXCEPTION_IF_NULL(k_value_ptr);
      auto k_tensor = k_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(k_tensor);
      auto k_val = reinterpret_cast<int *>(k_tensor->data_c());
      size_t k_val_size = LongToSize(k_tensor->DataSize());
      CheckAndConvertUtils::CheckInRange<int64_t>("k_size", SizeToLong(k_val_size), kIncludeBoth,
                                                  {check_num1, check_num2}, prim_name);

      int64_t max_diag_len = 0;
      CheckAndConvertUtils::CheckInteger("diagonal_rank", SizeToLong(diagonal_rank), kGreaterEqual, check_num1,
                                         prim_name);
      int64_t last_shape_diagonal = diagonal_shape[diagonal_rank - 1];

      if (k_val_size == 1 || k_val[0] == k_val[1]) {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row, col}, prim_name);
        if (SizeToLong(diagonal_rank) != rank - 1) {
          MS_EXCEPTION(ValueError) << "For " << prim_name << ", diagonal rank size don't match with x rank size.";
        }
        for (int64_t i = 0; i < rank - check_num2; i++) {
          if (diagonal_shape[i] != x_shape[i])
            MS_EXCEPTION(ValueError) << "For " << prim_name << ", diagonal shape value don't match with x shape value.";
        }
        max_diag_len = std::min(row + std::min(k_val[0], 0), col + std::min(-k_val[0], 0));
      } else {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row, col}, prim_name);
        CheckAndConvertUtils::CheckInRange<int64_t>("k[1]", k_val[1], kIncludeNeither, {-row, col}, prim_name);
        if (!(k_val[0] <= k_val[1])) {
          MS_EXCEPTION(ValueError) << "For " << prim_name << ", k[0] must not be greater than k[1].";
        }
        if (SizeToLong(diagonal_rank) != rank) {
          MS_EXCEPTION(ValueError) << "For " << prim_name << ", diagonal rank size don't match with x rank size.";
        }
        for (int64_t i = 0; i < rank - check_num2; i++) {
          if (diagonal_shape[i] != x_shape[i])
            MS_EXCEPTION(ValueError) << "For " << prim_name << ", diagonal shape value don't match with x shape value.";
        }
        max_diag_len = std::min(row + std::min(k_val[1], 0), col + std::min(-k_val[0], 0));
        int64_t in_row_diagonal = diagonal_shape[diagonal_rank - num2];
        int64_t num_diags = k_val[1] - k_val[0] + 1;
        if (num_diags != in_row_diagonal) {
          MS_EXCEPTION(ValueError) << "For " << prim_name
                                   << ", diagonal.shape[-2] is not equal to num_diags calculated by k[1] - k[0] + 1.";
        }
      }
      if (max_diag_len != last_shape_diagonal) {
        MS_EXCEPTION(ValueError) << "For " << prim_name << ", diagonal.shape[-1] is not equal to "
                                 << "the longest diagonal determined by k and input(x).";
      }

      return std::make_shared<abstract::Shape>(x_shape);
    }
    ShapeVector out_shape;
    ShapeVector infer_shape_min;
    ShapeVector infer_shape_max;
    (void)infer_shape_max.insert(infer_shape_max.end(), x_shape.begin(), x_shape.end());
    for (int64_t i = 0; i < rank; i++) {
      out_shape.push_back(-1);
      infer_shape_min.push_back(0);
    }
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
  MS_EXCEPTION(TypeError) << "For " << prim_name << ", input k must be tensor.";
}

TypePtr MatrixSetDiagV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();

  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto diagonal = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, num2);

  (void)abstract::CheckDtypeSame(prim_name, x, diagonal);
  auto x_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_type);
  if (!x_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s "
                            << " input must be tensor type but got " << x_type->ToString();
  }

  std::map<std::string, TypePtr> k_type;
  const std::set<TypePtr> valid_type = {kInt32};
  (void)k_type.emplace("k_type", input_args[num2]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(k_type, valid_type, prim_name);

  return x_type;
}
}  // namespace

AbstractBasePtr MatrixSetDiagV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input size", SizeToLong(input_args.size()), kEqual, input_num,
                                           primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = MatrixSetDiagV3InferType(primitive, input_args);
  auto infer_shape = MatrixSetDiagV3InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixSetDiagV3, prim::kPrimMatrixSetDiagV3, MatrixSetDiagV3Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

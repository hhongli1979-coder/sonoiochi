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

#include "ops/matrix_solve.h"
#include <set>
#include <map>
#include <string>

#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MatrixSolveInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  auto matrix_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto matrix_rank = SizeToLong(matrix_shape.size());
  auto rhs_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto rhs_rank = SizeToLong(rhs_shape.size());
  constexpr int is_matrix = 2;
  constexpr int position_row = 2;
  constexpr int position_col = 1;
  if (rhs_rank < is_matrix) {
    MS_EXCEPTION(ValueError) << "The rank of rhs need to Greater than or equal to 2, but got " << rhs_rank;
  }
  if (matrix_shape[matrix_rank - position_col] != matrix_shape[matrix_rank - position_row]) {
    MS_EXCEPTION(ValueError) << "The Matrix must be square matrix ";
  }
  if (matrix_shape[matrix_rank - position_col] != rhs_shape[rhs_rank - position_row]) {
    MS_EXCEPTION(ValueError) << "Input matrix and rhs are incompatible.";
  }
  if (matrix_shape[matrix_rank - position_col] < is_matrix) {
    MS_EXCEPTION(ValueError) << "The Matrix must be square matrix ";
  }
  if (matrix_shape[matrix_rank - position_row] < is_matrix) {
    MS_EXCEPTION(ValueError) << "The Matrix must be square matrix ";
  }
  return std::make_shared<abstract::Shape>(rhs_shape);
}

TypePtr MatrixSolveInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kComplex64, kComplex128};
  std::map<std::string, TypePtr> types;
  auto matrix_infer_type = input_args[0]->BuildType();
  auto rhs_infer_type = input_args[1]->BuildType();
  (void)types.insert({"matrix", matrix_infer_type});
  (void)types.insert({"rhs", rhs_infer_type});
  (void)CheckAndConvertUtils::CheckTensorTypeValid("matrix", matrix_infer_type, valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("rhs", rhs_infer_type, valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
  return matrix_infer_type;
}
}  // namespace

AbstractBasePtr MatrixSolveInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = MatrixSolveInferType(primitive, input_args);
  auto infer_shape = MatrixSolveInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
MIND_API_BASE_IMPL(MatrixSolve, PrimitiveC, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixSolve, prim::kPrimMatrixSolve, MatrixSolveInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

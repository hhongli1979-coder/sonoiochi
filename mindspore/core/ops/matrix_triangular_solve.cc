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

#include <set>
#include <string>
#include <vector>
#include <memory>
#include "ops/matrix_triangular_solve.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MatrixTriangularSolveInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::cout << "\n\n==============================In infer shape==============================\n\n" ;
  MS_EXCEPTION_IF_NULL(primitive);
  std::cout << "\n\n==============================Checking null prim==============================\n\n" ;
  auto prim_name = primitive->name();
  std::cout << "\n\n==============================Getting input shape==============================\n\n" ;
  auto matrix_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto rhs_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("input matrix rank", SizeToLong(matrix_shape.size()), kGreaterEqual, 2L,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input rhs rank", SizeToLong(rhs_shape.size()), kGreaterEqual, 2L,
                                           prim_name);

  std::cout << "\n\n==============================Getting shape done==============================\n" 
            << "matrix_shape: " << matrix_shape << ", rhs_shape: " << rhs_shape << "\n\n\n\n\n";

  std::cout << "\n\n==============================Geting inner most 2==============================\n\n" ;
  constexpr size_t offset = 2;
  std::vector<int> matrix_last(matrix_shape.end() - offset, matrix_shape.end());
  std::vector<int> rhs_last(rhs_shape.end() - offset, matrix_shape.end());
  int64_t matrix_row = matrix_last[0];
  int64_t matrix_col = matrix_last[1];
  int64_t rhs_row = rhs_last[0];

  std::cout << "\n\n==============================Getting inner most 2 done==============================\n" 
            << "matrix_row: " << matrix_row << ", rhs_row: " << rhs_row << "\n"
            << "matrix_col: " << matrix_col << ", rhs_col: " << rhs_last[1] << "\n";


  std::cout << "\n\n==============================Checking shape==============================\n\n" ;          
  if (matrix_row != rhs_row) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << " evaluator shapes of inputs can not do this operator, "
                               << "got " << matrix_row << " and " << rhs_row << " , with mstrix shape " << matrix_shape
                               << ", rhs shape " << rhs_shape ;
    }
  if (matrix_row != matrix_col) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << " evaluator shapes of inputs can not do this operator, "
                               << "got " << matrix_row << " and " << matrix_col << " , with mstrix shape " << matrix_shape
                               << ". Inner-most 2 demision of input matrix must be square";
    }
  
  std::cout << "\n\n==============================Getting output shape==============================\n\n" ;

  auto out_shape = std::make_shared<abstract::Shape>(rhs_shape);

  std::cout << "\n\n==============================Getting output shape done==============================\n"
            << "output shape: " << out_shape <<  "\n";
  return out_shape;
}

TypePtr MatrixTriangularSolveInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::cout << "\n\n=============================Infer type==============================\n\n" ;
  MS_EXCEPTION_IF_NULL(primitive);
  auto x_dtype = input_args[0]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32,  kFloat64,   kComplex64,     kComplex128};
  return CheckAndConvertUtils::CheckTensorTypeValid("input type", x_dtype, valid_types, primitive->name());
}
}  // namespace
AbstractBasePtr MatrixTriangularSolveInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  std::cout << "\n\n==============================Infer==============================\n\n" ;
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 2, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  return abstract::MakeAbstract(MatrixTriangularSolveInferShape(primitive, input_args), 
                                MatrixTriangularSolveInferType(primitive, input_args));
}

REGISTER_PRIMITIVE_EVAL_IMPL(MatrixTriangularSolve, prim::kPrimMatrixTriangularSolve, MatrixTriangularSolveInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore

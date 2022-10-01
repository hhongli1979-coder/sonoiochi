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
#include <string>
#include <vector>
#include <memory>
#include "ops/matrix_square_root.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MatrixSquareRootInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto matrix_shape = shape_map[kShape];

  (void)CheckAndConvertUtils::CheckInteger("input matrix rank", SizeToLong(matrix_shape.size()), kGreaterEqual, 2L,
                                           prim_name);

  constexpr size_t offset = 2;
  std::vector<int> matrix_last(matrix_shape.end() - offset, matrix_shape.end());
  int64_t matrix_row = matrix_last[0];
  int64_t matrix_col = matrix_last[1];
  if (matrix_row != matrix_col) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << " evaluator shapes of inputs can not do this operator, "
                               << "inner-most 2 dimension of the matrix should be same, "
                               << "got " << matrix_row << " and " << matrix_col << " , with matrix shape " << matrix_shape;
    }
  auto y_shape = std::make_shared<abstract::Shape>(matrix_shape);

  return y_shape;
}

TypePtr MatrixSquareRootInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto x_dtype = input_args[0]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kComplex64, kComplex128};
  CheckAndConvertUtils::CheckTensorTypeValid("input type", x_dtype, valid_types, primitive->name());
  return x_dtype;
}
} // namespace

AbstractBasePtr MatrixSquareRootInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
									  const std::vector<AbstractBasePtr> &input_args) {                
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, 1, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_shape = MatrixSquareRootInferShape(primitive, input_args);
  auto infer_type = MatrixSquareRootInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(MatrixSquareRoot, prim::kPrimMatrixSquareRoot, MatrixSquareRootInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore



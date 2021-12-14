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
#include "ops/tridiagonal_matmul.h"
#include <set>
#include <map>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr TridiagonalMatMulInferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto superdiag_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto maindiag_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto subdiag_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto rhs_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto superdiag_rank = SizeToLong(superdiag_shape.size());
  auto maindiag_rank = SizeToLong(maindiag_shape.size());
  auto subdiag_rank = SizeToLong(subdiag_shape.size());
  auto rhs_rank = SizeToLong(rhs_shape.size());
  constexpr int is_matrix = 2;
  constexpr int position_row = 2;
  constexpr int position_col = 1;
  CheckAndConvertUtils::CheckInteger("rhs rank", rhs_rank, kGreaterEqual, is_matrix, prim_name);
  CheckAndConvertUtils::Check("superdiag size", superdiag_shape[superdiag_rank - position_col], kEqual, "rhs row size",
                              rhs_shape[rhs_rank - position_row], prim_name);
  CheckAndConvertUtils::Check("maindiag size", maindiag_shape[maindiag_rank - position_col], kEqual, "rhs row size",
                              rhs_shape[rhs_rank - position_row], prim_name);
  CheckAndConvertUtils::Check("subdiag size", subdiag_shape[subdiag_rank - position_col], kEqual, "rhs row size",
                              rhs_shape[rhs_rank - position_row], prim_name);
  return std::make_shared<abstract::Shape>(rhs_shape);
}

TypePtr TridiagonalMatMulInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  std::set<TypePtr> check_list = {kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  auto superdiag_infer_type = input_args[0]->BuildType();
  auto maindiag_infer_type = input_args[1]->BuildType();
  auto subdiag_infer_type = input_args[2]->BuildType();
  auto rhs_infer_type = input_args[3]->BuildType();
  CheckAndConvertUtils::CheckTensorTypeValid("input_superdiag", superdiag_infer_type, check_list, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("input_maindiag", maindiag_infer_type, check_list, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("input_subdiag", subdiag_infer_type, check_list, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("input_rhs", rhs_infer_type, check_list, prim->name());
  return superdiag_infer_type;
}
}  // namespace

AbstractBasePtr TridiagonalMatMulInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = TridiagonalMatMulInferType(primitive, input_args);
  auto infer_shape = TridiagonalMatMulInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(TridiagonalMatMul, prim::kPrimTridiagonalMatMul, TridiagonalMatMulInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

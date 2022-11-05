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
#include <vector>
#include <memory>
#include <map>
#include <string>

#include "ops/ormqr.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr OrmqrInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const int64_t kInputNoBatch = 2;
  const int64_t kInputWithBatch = 3;
  const size_t kBatchIndex = 3;
  const size_t kRowIndex = 2;
  const size_t kColIndex = 1;
  const size_t kTwo = 2;
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto tau_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto other_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  if (x_shape.size() != kInputNoBatch && x_shape.size() != kInputWithBatch) {
    MS_EXCEPTION(ValueError) << "For Ormqr, the rank of x must be equal to 2 or 3"
                             << ", but got x rank " << x_shape.size() << ".";
  }
  if (other_shape.size() != kInputNoBatch && other_shape.size() != kInputWithBatch) {
    MS_EXCEPTION(ValueError) << "For Ormqr, the rank of other must be equal to 2 or 3"
                             << ", but got other rank " << x_shape.size() << ".";
  }
  bool left = GetValue<bool>(primitive->GetAttr("left"));
  size_t left_size_condition = left ? kRowIndex : kColIndex;
  if (*(other_shape.end() - left_size_condition) < *(tau_shape.end() - 1)) {
    MS_EXCEPTION(ValueError) << "For Ormqr, other.shape[" << -left_size_condition
                             << "] must be greater than or equal to tau.shape[-1]";
  }
  if (*(other_shape.end() - left_size_condition) != *(x_shape.end() - kTwo)) {
    MS_EXCEPTION(ValueError) << "For Ormqr, other.shape[" << -left_size_condition
                             << "] must be equal to input.shape[-2]";
  }
  int64_t rank = x_shape.size();
  if (x_shape.size() != other_shape.size()) {
    MS_EXCEPTION(ValueError) << "For Ormqr, expected other to have the same rank as input, but got"
                             << " other.ndim equal to " << other_shape.size() << "and input.ndim is equal to "
                             << x_shape.size() << ".";
  }
  if ((x_shape.size() - 1) != tau_shape.size()) {
    MS_EXCEPTION(ValueError) << "For Ormqr, rank of tau should be one dimension less than rank of x"
                             << ", but rank of x is" << x_shape.size() << " and "
                             << "rank of tau is " << tau_shape.size() << ".";
  }
  if (rank == kInputWithBatch) {
    if (x_shape[rank - kBatchIndex] != tau_shape[rank - kBatchIndex]) {
      MS_EXCEPTION(ValueError) << "For Ormqr, x and tau should share the same batch size"
                               << ", but x is of batch size " << x_shape[rank - kBatchIndex] << ","
                               << " and tau is of batch size " << tau_shape[rank - kBatchIndex] << ".";
    }
    if (other_shape[rank - kBatchIndex] != x_shape[rank - kBatchIndex]) {
      MS_EXCEPTION(ValueError) << "For Ormqr, x and other should share the same batch size"
                               << ", but x is of batch size " << x_shape[rank - kBatchIndex] << ","
                               << " and other is of batch size " << other_shape[rank - kBatchIndex] << ".";
    }
  }

  return std::make_shared<abstract::Shape>(other_shape);
}

TypePtr OrmqrInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kComplex64, kComplex128};
  std::map<std::string, TypePtr> types;
  auto x_type = input_args[0]->BuildType();
  (void)types.emplace("x", x_type);
  (void)types.emplace("tau", input_args[kInputIndex1]->BuildType());
  (void)types.emplace("other", input_args[kInputIndex2]->BuildType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
  return x_type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(Ormqr, BaseOperator);
AbstractBasePtr OrmqrInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = OrmqrInferType(primitive, input_args);
  auto infer_shape = OrmqrInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Ormqr, prim::kPrimOrmqr, OrmqrInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

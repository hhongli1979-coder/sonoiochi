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

#include "ops/grad/sparse_add_grad.h"

#include <set>
#include <map>
#include <string>
#include <vector>
#include <memory>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
const size_t kONE = 1;
const size_t kTWO = 2;

TuplePtr SparseAddGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto backprop_val_grad_type = input_args[0]->BuildType();
  auto x1_indices_type = input_args[1]->BuildType();
  auto x2_indices_type = input_args[2]->BuildType();
  auto sum_indices_type = input_args[3]->BuildType();
  const std::set<TypePtr> valid_types = {kInt8, kInt16, kInt32, kInt64, kFloat32, kFloat64, kComplex64, kComplex128};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("backprop_val_grad", backprop_val_grad_type, valid_types,
                                                   prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x1_indices", x1_indices_type, {kInt64}, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x2_indices", x2_indices_type, {kInt64}, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("sum_indices", sum_indices_type, {kInt64}, prim->name());
  std::vector<TypePtr> types_list = {input_args[0]->BuildType(), input_args[0]->BuildType()};
  return std::make_shared<Tuple>(types_list);
}

abstract::TupleShapePtr SparseAddGradInferShape(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto backprop_val_grad_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto x1_indices_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto x2_indices_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto sum_indices_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  if (x1_indices_shape.size() != kTWO || x2_indices_shape.size() != kTWO || sum_indices_shape.size() != kTWO) {
    MS_EXCEPTION(ValueError) << "For SparseAddGrad, input x1_indices should be a 2-D tensor"
                             << ", input x2_indices should be a 2-D tensor"
                             << ", input sum_indices should be a 2-D tensor"
                             << ", while dim0 = " << x1_indices_shape.size() << ", dim1 = " << x2_indices_shape.size()
                             << ", dim2 = " << sum_indices_shape.size();
  }
  if (x1_indices_shape[1] != sum_indices_shape[1]) {
    MS_EXCEPTION(ValueError)
      << "For " << prim_name
      << ", second dimsize of `x1_indices` and second dimsize of `sum_indices` should be the same"
      << ", while x1_indices_shape[1] is " << x1_indices_shape[1] << ", sum_indices_shape[1] is "
      << sum_indices_shape[1];
  }
  if (x2_indices_shape[1] != sum_indices_shape[1]) {
    MS_EXCEPTION(ValueError)
      << "For " << prim_name
      << ", second dimsize of `x2_indices` and second dimsize of `sum_indices` should be the same"
      << ", while x2_indices_shape[1] is " << x2_indices_shape[1] << ", sum_indices_shape[1] is "
      << sum_indices_shape[1];
  }
  if (backprop_val_grad_shape.size() != kONE) {
    MS_EXCEPTION(ValueError) << "For SparseAddGrad, input backprop_val_grad should be a 1-D tensor"
                             << ", but dim = " << backprop_val_grad_shape.size();
  }
  if (backprop_val_grad_shape[0] != sum_indices_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", shape of `backprop_val_grad` and first dimsize of `sum_indices` should be the same"
                             << ", while backprop_val_grad_shape.size() is " << backprop_val_grad_shape[0]
                             << ", sum_indices_shape[0] is " << sum_indices_shape[0];
  }
  std::vector<BaseShapePtr> shapes_list;
  ShapeVector x1_val_grad_shape = {x1_indices_shape[0]};
  ShapeVector x2_val_grad_shape = {x2_indices_shape[0]};
  (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(x1_val_grad_shape));
  (void)shapes_list.emplace_back(std::make_shared<abstract::Shape>(x2_val_grad_shape));
  return std::make_shared<abstract::TupleShape>(shapes_list);
}
}  // namespace

AbstractBasePtr SparseAddGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = SparseAddGradInferType(primitive, input_args);
  auto infer_shape = SparseAddGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseAddGrad, prim::kPrimSparseAddGrad, SparseAddGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

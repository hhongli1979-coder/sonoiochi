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

#include <map>
#include <set>
#include <string>

#include "ops/choleskygrad.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr CholeskyGradInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  const int64_t kInputDimension = 2;
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto x_shapetrack =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->GetShapeTrack())[kShape];
  if (x_shape[0] == 0 && x_shape[1] == 0) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name() << " input x is an empty tensor.";
  }
  if (grad_shape[0] == 0 && grad_shape[1] == 0) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name() << " input grad is an empty tensor.";
  }
  (void)CheckAndConvertUtils::CheckInteger("x dimension", x_shape.size(), kEqual, kInputDimension, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("grad dimension", grad_shape.size(), kEqual, kInputDimension, prim_name);
  if (x_shape[0] != x_shape[1]) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name() << " input x is not square.";
  }
  if (grad_shape[0] != grad_shape[1]) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name() << " input x is not square.";
  }
  if (x_shape[0] != grad_shape[1]) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name() << " input x and grad's shape are not same.";
  }
  return std::make_shared<abstract::Shape>(x_shapetrack);
}
TypePtr CholeskyGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto x_type = input_args[kInputIndex0]->BuildType();
  auto grad_type = input_args[kInputIndex1]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("grad", grad_type, valid_types, primitive->name());
  return x_type;
}
}  // namespace

MIND_API_BASE_IMPL(CholeskyGrad, PrimitiveC, BaseOperator);
AbstractBasePtr CholeskyGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 2;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  auto infer_type = CholeskyGradInferType(primitive, input_args);
  auto infer_shape = CholeskyGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(CholeskyGrad, prim::kPrimCholeskyGrad, CholeskyGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

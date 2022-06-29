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

#include "ops/fills_v2.h"
#include <set>
#include <memory>
#include <string>
#include <algorithm>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
float FillsV2::get_value() const {
  auto value_ptr = this->GetAttr("value");
  return GetValue<float>(value_ptr);
}

namespace {
abstract::ShapePtr FillsV2InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto value_build = input_args[1]->BuildValue();
  if (value_build->isa<FloatImm>()) {
    auto raw_value = GetValue<float>(value_build);
    primitive->AddAttr("value", MakeValue(static_cast<float>(raw_value)));
  } else {
    MS_EXCEPTION(TypeError) << "For FillsV2, the type of value must be float, but got "
                             << input_args[1]->BuildType()->ToString() << " .";
  }

  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape());
  auto x_shape = x_shape_map[kShape];
  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr FillsV2InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = prim->name();
  auto x_type = input_args[kInputIndex0]->BuildType();
  const std::set<TypePtr> x_valid_types = {kInt16, kInt32, kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, x_valid_types, op_name);
  return x_type;
}
}  // namespace

AbstractBasePtr FillsV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNum, primitive->name());
  auto infer_type = FillsV2InferType(primitive, input_args);
  auto infer_shape = FillsV2InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
MIND_API_OPERATOR_IMPL(FillsV2, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(FillsV2, prim::kPrimFillsV2, FillsV2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

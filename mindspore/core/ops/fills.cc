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

#include "ops/fills.h"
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
namespace {
abstract::ShapePtr FillsInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  if (input_args[kInputIndex1]->isa<abstract::AbstractTensor>()) {
    auto value_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
    auto value_rank = SizeToLong(value_shape.size());
    (void)CheckAndConvertUtils::CheckInteger("rank of 'value'", value_rank, kEqual, 0, primitive->name());
  }

  // getattr, 如果不存在就插一个进去，如果存在，就读值
  auto infer_count_attr = primitive->GetAttr("infer_count");
  if (infer_count_attr == nullptr) {
    MS_LOG(INFO) << "Fills first time infer, set attr: infer_count to 1.";
    primitive->AddAttr("infer_count", MakeValue(static_cast<int64_t>(1)));

  } else {
    auto infer_count = GetValue<int64_t>(infer_count_attr);
    if (infer_count == static_cast<int64_t>(1)) {
      MS_LOG(INFO) << "Fills second time infer, get value from tensor.";
      if (!input_args[1]->BuildValue()->isa<AnyValue>() && !input_args[1]->BuildValue()->isa<None>()) {
        MS_LOG(INFO) << "Fills value is not None or AnyValue.";
        auto value_build = input_args[1]->BuildValue();
        auto value_tensor = value_build->cast<tensor::TensorPtr>();
        auto value_ptr = value_tensor->data_c();
        float *value_ptr_float = reinterpret_cast<float *>(value_ptr);
        float raw_value = value_ptr_float[0];
        primitive->AddAttr("value", MakeValue(raw_value));
        MS_LOG(INFO) << "Fills add attr value, which is " << raw_value;
        primitive->DelAttr("infer_count");
      }
    } else {
      MS_EXCEPTION(ValueError) << "Fills infer_count is not 1, which is " << infer_count;
    }
  }

  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape());
  auto x_shape = x_shape_map[kShape];
  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr FillsInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = prim->name();
  auto value_type = input_args[kInputIndex1]->BuildType();
  (void)CheckAndConvertUtils::CheckTypeValid("value", value_type, {kFloat32}, op_name);
  auto x_type = input_args[kInputIndex0]->BuildType();
  const std::set<TypePtr> x_valid_types = {kInt8, kInt16, kInt32, kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, x_valid_types, op_name);
  return x_type;
}
}  // namespace

MIND_API_OPERATOR_IMPL(Fills, BaseOperator);
AbstractBasePtr FillsInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNum, primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = FillsInferType(primitive, input_args);
  auto infer_shape = FillsInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Fills, prim::kPrimFills, FillsInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

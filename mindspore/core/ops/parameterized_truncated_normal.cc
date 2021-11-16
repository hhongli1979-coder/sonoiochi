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
#include "ops/parameterized_truncated_normal.h"
#include <algorithm>
#include <functional>
#include <string>
#include <vector>
#include <memory>
#include <set>
#include "abstract/abstract_value.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "ops/primitive_c.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ParameterizedTruncatedNormalInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto value_ptr = primitive->GetAttr(kShape);
  auto input_x = GetValue<std::vector<int64_t>>(value_ptr);
  CheckAndConvertUtils::Check("x shape", SizeToLong(x_shape.size()), kLessEqual, SizeToLong(input_x.size()), prim_name);
  auto outer_dim_offset = input_x.size() - x_shape.size();
  bool flag = true;
  if (input_x.end() == find(input_x.begin(), input_x.end(), -1)) {
    flag = false;
  } else {
    flag = true;
  }

  if (flag) {
    for (size_t i = 0; i < input_x.size(); i++) {
      if (input_x[i] == -1) {
        if (i < outer_dim_offset) {
          MS_EXCEPTION(ValueError) << " -1 in init shape is in an incompatible "
                                      "location with given input tensor, -1 index in init shape: "
                                   << i << " but -1 can only be in index" << x_shape.size()
                                   << "onwards for this input.";
        }
        input_x[i] = x_shape[i - outer_dim_offset];
      }
    }
  }
  auto x_shape_ptr = std::make_shared<abstract::Shape>(input_x);
  (void)primitive->AddAttr("shape", MakeValue(input_x));
  for (size_t i = 0; i < x_shape.size(); i++) {
    if (input_x[i + outer_dim_offset] != x_shape[i] && x_shape[i] != 1) {
      MS_EXCEPTION(ValueError) << "Not support shapes for ParameterizedTruncatedNormal, x_shape: "
                               << input_args[0]->BuildShape()->ToString()
                               << ", target shape: " << x_shape_ptr->ToString();
    }
  }
  return x_shape_ptr;
}

TypePtr ParameterizedTruncatedNormalInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 5;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto shape = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto mean = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  auto stdevs = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);
  auto min = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 3);
  auto max = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 4);

  auto input_type_mean = input_args[1]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type_mean);
  if (!input_type_mean->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s"
                            << " input must be tensor type but got " << input_type_mean->ToString();
  }

  const std::set<TypePtr> valid_types_mean = {kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("mean", input_type_mean, valid_types_mean, prim_name);
  (void)abstract::CheckDtypeSame(prim_name, mean, stdevs);
  (void)abstract::CheckDtypeSame(prim_name, mean, min);
  (void)abstract::CheckDtypeSame(prim_name, mean, max);

  auto input_type_shape = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type_shape);
  if (!input_type_shape->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s"
                            << " input must be tensor type but got " << input_type_shape->ToString();
  }
  const std::set<TypePtr> valid_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("shape", input_type_shape, valid_types, prim_name);
  return input_type_mean;
}
}  // namespace

    AbstractBasePtr ParameterizedTruncatedNormalInfer(const abstract::AnalysisEnginePtr &,
    const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
        MS_EXCEPTION_IF_NULL(primitive);
        const int64_t kInputsNum = 5;
        CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
        auto infer_type = ParameterizedTruncatedNormalInferType(primitive, input_args);
        auto infer_shape = ParameterizedTruncatedNormalInferShape(primitive, input_args);
        return abstract::MakeAbstract(infer_shape, infer_type);
    }

    REGISTER_PRIMITIVE_EVAL_IMPL(ParameterizedTruncatedNormal, prim::kPrimParameterizedTruncatedNormal,
    ParameterizedTruncatedNormalInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore

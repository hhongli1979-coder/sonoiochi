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
#include "ops/randperm.h"
#include <memory>
#include <set>
#include <vector>
// #include <climits>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
int64_t GetDtypeMaxForCheckOverFlow(TypePtr tid) {
  int64_t max = 0;
  int64_t max_float16 = 65504;
  switch (tid->type_id()) {
    case kNumberTypeUInt8:
      max = UCHAR_MAX;
      break;
    case kNumberTypeInt8:
      max = SCHAR_MAX;
      break;
    case kNumberTypeInt16:
      max = SHRT_MAX;
      break;
    case kNumberTypeInt32:
      max = INT_MAX;
      break;
    case kNumberTypeFloat16:
      max = max_float16;
      break;
    default:
      max = LONG_MAX - 1;
      break;
  }
  return max;
}

abstract::ShapePtr RandpermInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(primitive);
  auto n_data_ptr = primitive->GetAttr("n");
  MS_EXCEPTION_IF_NULL(n_data_ptr);
  int64_t n_data = GetValue<int64_t>(n_data_ptr);
  if (n_data - static_cast<int64_t>(n_data) != 0) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', the required attr n is not an integer, but got data: " << n_data << ".";
  }
  if (n_data <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the required attr n must be positive, but got data: " << n_data << ".";
  }
  std::vector<int64_t> out_shape;
  out_shape.push_back(n_data);
  (void)CheckAndConvertUtils::CheckPositiveVector("n", out_shape, prim_name);
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr RandpermInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  const int64_t input_num = 0;
  auto n_data_ptr = prim->GetAttr("n");
  MS_EXCEPTION_IF_NULL(n_data_ptr);
  int64_t n_data = GetValue<int64_t>(n_data_ptr);
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, prim_name);
  auto dtype_value = prim->GetAttr("dtype");
  if (!dtype_value->isa<Type>()) {
    MS_EXCEPTION(TypeError) << "For Randperm, the dtype of " << prim_name << "is invalid!";
  }
  auto output_type = dtype_value->cast<TypePtr>();
  int64_t max_data = GetDtypeMaxForCheckOverFlow(output_type);
  if (n_data > max_data + 1) {
    MS_EXCEPTION(ValueError) << "For '" << prim->name() << "', n_data must be less than or equal to max_data "
                             << "of its type +1, but got data: " << n_data << ".";
  }
  const std::set<TypePtr> valid_output_types = {kInt32, kInt64, kInt16, kInt8, kUInt8, kFloat16, kFloat32, kFloat64};
  return CheckAndConvertUtils::CheckSubClass("dtype", output_type, valid_output_types, prim_name);
}
}  // namespace

MIND_API_OPERATOR_IMPL(Randperm, BaseOperator);

AbstractBasePtr RandpermInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 0;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputsNum, primitive->name());
  auto infer_type = RandpermInferType(primitive, input_args);
  auto infer_shape = RandpermInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Randperm, prim::kPrimRandperm, RandpermInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

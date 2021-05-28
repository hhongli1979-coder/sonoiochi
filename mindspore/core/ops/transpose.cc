/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/transpose.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr TransposeInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_min_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kMinShape];
  auto x_max_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kMaxShape];
  auto p_value = CheckAndConvertUtils::CheckAttrTupleInt("perm", input_args[1]->BuildValue(), "transpose");
  if (x_shape.size() != p_value.size()) {
    MS_EXCEPTION(ValueError) << "The dimension of x " << x_shape.size() << " and perm "
                             << p_value.size() << " must be equal.";
  }
  for (auto i : p_value) {
    CheckAndConvertUtils::CheckInteger("perm element",  i, kGreaterEqual, 0, op_name);
    CheckAndConvertUtils::CheckInteger("perm element",  i, kLessThan, p_value.size(), op_name);
  }
  std::vector<int64_t> tmp(p_value);
  for (auto it = tmp.begin(); it != tmp.end(); ) {
    auto dim = *it;
    it = tmp.erase(it);
    if (std::find(tmp.begin(), tmp.end(), dim) != tmp.end()) {
      MS_EXCEPTION(ValueError) << "The value of perm is wrong";
    }
  }
  std::vector<int64_t> in_shape;
  for (auto i : p_value) {
    in_shape.push_back(x_shape[i]);
  }
  if (!x_min_shape.empty() && !x_max_shape.empty()) {
    std::vector<int64_t> min_shape;
    std::vector<int64_t> max_shape;
    for (auto i : p_value) {
      min_shape.push_back(x_min_shape[i]);
      max_shape.push_back(x_max_shape[i]);
    }
    return std::make_shared<abstract::Shape>(in_shape, min_shape, max_shape);
  } else {
    return std::make_shared<abstract::Shape>(in_shape);
  }
}

TypePtr TransposeInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  // check
  return CheckAndConvertUtils::CheckSubClass("x", input_args[0]->BuildType(), {kTensorType}, prim->name());
}
}  // namespace

AbstractBasePtr TransposeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  CheckAndConvertUtils::CheckInteger("Transpose infer", input_args.size(), kEqual, 2, primitive->name());
  auto abs = std::make_shared<abstract::AbstractTensor>(TransposeInferType(primitive, input_args),
                                                        TransposeInferShape(primitive, input_args));
  return abs;
}
REGISTER_PRIMITIVE_EVAL_IMPL(Transpose, prim::kPrimTranspose, TransposeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

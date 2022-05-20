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

#include "ops/gumbel_softmax.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
void GumbelSoftmax::set_tau(const float &tau) { (void)this->AddAttr(kTau, api::MakeValue(tau)); }
void GumbelSoftmax::set_hard(const bool &hard) { (void)this->AddAttr(kHard, api::MakeValue(hard)); }
void GumbelSoftmax::set_dim(const int64_t &dim) { (void)this->AddAttr(kDim, api::MakeValue(dim)); }

float GumbelSoftmax::get_tau() const {
  auto value_ptr = GetAttr(kTau);
  return GetValue<float>(value_ptr);
}
bool GumbelSoftmax::get_hard() const {
  auto value_ptr = GetAttr(kHard);
  return GetValue<bool>(value_ptr);
}
int64_t GumbelSoftmax::get_dim() const {
  auto value_ptr = GetAttr(kDim);
  return GetValue<int64_t>(value_ptr);
}

void GumbelSoftmax::Init(const float tau = 1, const bool hard = false, const int64_t dim = -1) {
  auto op_name = this->name();
  this->set_tau(tau);
  this->set_hard(hard);
  this->set_dim(dim);
}

namespace {
abstract::ShapePtr SoftMaxInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  (void)CheckAndConvertUtils::CheckValue<size_t>("input size", input_args.size(), kEqual, 1, op_name);

  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  if (shape_map.empty()) {
    // Scalar input, has no shape
    return std::make_shared<abstract::Shape>(std::vector<int64_t>());
  }
  auto in_shape = shape_map[kShape];
  auto min_shape = shape_map[kMinShape];
  auto max_shape = shape_map[kMaxShape];

  if (min_shape.size() != 0 && max_shape.size() != 0) {
    return std::make_shared<abstract::Shape>(in_shape, min_shape, max_shape);
  }
  return std::make_shared<abstract::Shape>(in_shape);
}

TypePtr SoftMaxInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << ", the input args used for infer shape and type is necessary, but missing it.";
  }
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  return CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, prim->name());
}
}  // namespace

MIND_API_OPERATOR_IMPL(GumbelSoftmax, BaseOperator);
AbstractBasePtr GumbelSoftmaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(SoftMaxInferShape(primitive, input_args), SoftMaxInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(GumbelSoftmax, prim::kPrimGumbelSoftmax, GumbelSoftmaxInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

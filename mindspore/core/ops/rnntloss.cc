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

#include "ops/rnntloss.h"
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
void RNNTLoss::set_blank_label(const std::vector<int64_t> &blank_label) {
  (void)this->AddAttr(kBlankLabel, api::MakeValue(blank_label));
}

std::vector<int64_t> RNNTLoss::get_blank_label() const {
  auto value_ptr = GetAttr(kBlankLabel);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

void RNNTLoss::Init(const int64_t blank_label) {
  auto op_name = this->name();
  std::vector<int64_t> blank_label_vec = {blank_label};
  (void)CheckAndConvertUtils::CheckInteger("blank_label_len", SizeToLong(blank_label_vec.size()), kEqual, 1, op_name);

  this->set_blank_label(blank_label_vec);
}

namespace {
abstract::TupleShapePtr RNNTLossInferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto acts_shape = shape_map[kShape];
  auto acts_shape_min = shape_map[kMinShape];
  auto acts_shape_max = shape_map[kMaxShape];
  (void)CheckAndConvertUtils::CheckInteger("acts shape size", acts_shape.size(), kEqual, 4, op_name);

  std::vector<int64_t> costs_shape = {acts_shape[0]};
  auto costs_shape_ptr = std::make_shared<abstract::Shape>(costs_shape);
  abstract::ShapePtr grads_shape;
  if (acts_shape_min.size() != 0 && acts_shape_max.size() != 0) {
    grads_shape = std::make_shared<abstract::Shape>(acts_shape, acts_shape_min, acts_shape_max);
  } else {
    grads_shape = std::make_shared<abstract::Shape>(acts_shape);
  }

  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{costs_shape_ptr, grads_shape});
}

TypePtr RNNTLossInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
    MS_LOG(EXCEPTION) << "For '" << prim->name()
                      << ", the input args used for infer shape and type is necessary, but missing it.";
  }
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  TypePtr grads_type =
    CheckAndConvertUtils::CheckTensorTypeValid("acts", input_args[0]->BuildType(), valid_types, prim->name());

  std::vector<TypePtr> type_tuple;
  type_tuple.push_back(kInt32);
  type_tuple.push_back(grads_type);
  return std::make_shared<Tuple>(type_tuple);
}
}  // namespace

MIND_API_OPERATOR_IMPL(RNNTLoss, BaseOperator);
AbstractBasePtr RNNTLossInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(RNNTLossInferShape(primitive, input_args), RNNTLossInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(RNNTLoss, prim::kPrimRNNTLoss, RNNTLossInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

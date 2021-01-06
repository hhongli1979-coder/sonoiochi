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

#include <set>
#include <map>
#include <string>
#include <vector>

#include "c_ops/sparse_softmax_cross_entropy.h"
#include "c_ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace {
abstract::ShapePtr SparseSoftmaxCrossEntropyInferShape(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto sparse_softmax_cross_entropy_prim = primitive->cast<PrimSparseSoftmaxCrossEntropyPtr>();
  MS_EXCEPTION_IF_NULL(sparse_softmax_cross_entropy_prim);
  auto prim_name = sparse_softmax_cross_entropy_prim->name();
  CheckAndConvertUtils::CheckInteger("sparse_softmax_cross_entropy_infer", input_args.size(), kEqual, 2, prim_name);
  auto logits_shape =
    CheckAndConvertUtils::ConvertShapePtrToShape("logits shape", input_args[0]->BuildShape(), prim_name);
  auto labels_shape =
    CheckAndConvertUtils::ConvertShapePtrToShape("labels shape", input_args[1]->BuildShape(), prim_name);
  CheckAndConvertUtils::Check("logits shape", logits_shape[0], kEqual, "labels shape", labels_shape[0],
                              sparse_softmax_cross_entropy_prim->name());
  auto is_grad = sparse_softmax_cross_entropy_prim->get_grad();
  std::vector<int64_t> loss_shape;
  if (is_grad == true) {
    return std::make_shared<abstract::Shape>(logits_shape);
  }
  return std::make_shared<abstract::Shape>(loss_shape);
}

TypePtr SparseSoftmaxCrossEntropyInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypeId> logits_types = {kNumberTypeFloat16, kNumberTypeFloat32};
  const std::set<TypeId> labels_types = {kNumberTypeInt32, kNumberTypeInt64};
  auto logits_type = input_args[0]->BuildType();
  auto labels_type = input_args[1]->BuildType();
  CheckAndConvertUtils::CheckTensorTypeValid("logits_type", logits_type, logits_types, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("labels_type", labels_type, labels_types, prim->name());
  std::map<std::string, TypePtr> types;
  types.emplace("logit_type", input_args[0]->BuildType());
  auto infer_type = CheckAndConvertUtils::CheckTensorTypeSame(types, logits_types, prim->name());
  return TypeIdToType(infer_type);
}
}  // namespace

void SparseSoftmaxCrossEntropy::Init(const bool grad) { this->set_grad(grad); }

void SparseSoftmaxCrossEntropy::set_grad(const bool grad) { this->AddAttr(kGrad, MakeValue(grad)); }

bool SparseSoftmaxCrossEntropy::get_grad() const {
  auto value_ptr = GetAttr(kGrad);
  return GetValue<bool>(value_ptr);
}

AbstractBasePtr SparseSoftmaxCrossEntropyInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(
    SparseSoftmaxCrossEntropyInferType(primitive, input_args),
    SparseSoftmaxCrossEntropyInferShape(primitive, input_args)->shape());
}

REGISTER_PRIMITIVE_EVAL_IMPL(SparseSoftmaxCrossEntropy, prim::kPrimSparseSoftmaxCrossEntropy,
                             SparseSoftmaxCrossEntropyInfer);
REGISTER_PRIMITIVE_C(kNameSparseSoftmaxCrossEntropy, SparseSoftmaxCrossEntropy);
}  // namespace mindspore
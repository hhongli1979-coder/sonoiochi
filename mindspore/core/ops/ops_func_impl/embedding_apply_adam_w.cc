/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <vector>

#include "ops/ops_func_impl/embedding_apply_adam_w.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kGradIndex = 8;
constexpr size_t kKeysIndex = 9;
constexpr size_t kMaxGradNormIndex = 10;
constexpr size_t kEmbeddingDimIndex = 11;
constexpr size_t kAmsgradIndex = 12;
}  // namespace
int32_t EmbeddingApplyAdamWFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  auto embedding_dim_opt = GetScalarValue<int64_t>(input_args[kEmbeddingDimIndex]->GetValue());
  if (MS_UNLIKELY(!embedding_dim_opt.has_value())) {
    return OP_CHECK_RETRY;
  }

  auto embedding_dim = embedding_dim_opt.value();
  if (MS_UNLIKELY(embedding_dim <= 0)) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name()
                             << ", the value of  embedding_dim must be greater than 0, but got " << embedding_dim
                             << ".";
  }

  const auto &keys_shape = input_args[kKeysIndex]->GetShape()->GetShapeVector();
  if (MS_UNLIKELY(IsDynamic(keys_shape))) {
    return OP_CHECK_RETRY;
  }

  auto keys_num = std::accumulate(keys_shape.begin(), keys_shape.end(), int64_t(1), std::multiplies<int64_t>());
  if (MS_UNLIKELY(keys_num <= 0)) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name() << ", Num of keys should be greater than 0, but got "
                             << keys_num << ".";
  }

  const auto &grad_shape = input_args[kGradIndex]->GetShape()->GetShapeVector();
  if (MS_UNLIKELY(IsDynamic(grad_shape))) {
    return OP_CHECK_RETRY;
  }

  auto grad_num = std::accumulate(grad_shape.begin(), grad_shape.end(), int64_t(1), std::multiplies<int64_t>());
  if (MS_UNLIKELY(keys_num * embedding_dim != grad_num)) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name()
                             << ", Num of grad should be equal to embedding_dim * keys_num, but got grad_num: "
                             << grad_num << ", embedding_dim: " << embedding_dim << ", keys_num: " << keys_num << ".";
  }

  auto amsgrad_opt = GetScalarValue<bool>(input_args[kAmsgradIndex]->GetValue());
  if (MS_UNLIKELY(!amsgrad_opt.has_value())) {
    return OP_CHECK_RETRY;
  }

  auto amsgrad = amsgrad_opt.value();
  if (amsgrad) {
    const auto &max_grad_norm_type = input_args[kMaxGradNormIndex]->GetType();
    if (MS_UNLIKELY(max_grad_norm_type->isa<TypeNone>())) {
      MS_EXCEPTION(ValueError) << "For " << primitive->name()
                               << ", when amsgrad is true, max_grad_norm should not be None.";
    }

    const auto &max_grad_norm_shape = input_args[kMaxGradNormIndex]->GetShape()->GetShapeVector();
    auto max_grad_norm_num =
      std::accumulate(max_grad_norm_shape.begin(), max_grad_norm_shape.end(), int64_t(1), std::multiplies<int64_t>());

    if (MS_UNLIKELY(keys_num * embedding_dim != max_grad_norm_num)) {
      MS_EXCEPTION(ValueError)
        << "For " << primitive->name()
        << ", Num of max_grad_norm should be equal to embedding_dim * keys_num, but got max_grad_norm_num: "
        << max_grad_norm_num << ", embedding_dim: " << embedding_dim << ", keys_num: " << keys_num << ".";
    }
  }

  return OP_CHECK_SUCCESS;
}

void EmbeddingApplyAdamWFuncImpl::CheckInputShapes(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  CheckTensorRank(primitive, input_args[0], "var_handle");
  CheckTensorRank(primitive, input_args[1], "beta1_power");
  CheckTensorRank(primitive, input_args[2], "beta2_power");
  CheckTensorRank(primitive, input_args[3], "lr");
  CheckTensorRank(primitive, input_args[4], "weight_decay");
  CheckTensorRank(primitive, input_args[5], "beta1");
  CheckTensorRank(primitive, input_args[6], "beta2");
  CheckTensorRank(primitive, input_args[7], "epsilon");
  CheckTensorRank(primitive, input_args[8], "grad", 1);
  CheckTensorRank(primitive, input_args[9], "keys", 1);
}

void EmbeddingApplyAdamWFuncImpl::CheckInputTypes(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto var_handle_type = input_args[kInputIndex0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("var_handle", var_handle_type, {kInt32}, prim_name);

  auto keys_type = input_args[kInputIndex9]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("keys", keys_type, {kInt64}, prim_name);

  const std::set<TypePtr> grad_types = {kFloat16, kFloat32};
  auto grad_type = input_args[kInputIndex8]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("grad", grad_type, grad_types, prim_name);

  std::map<std::string, TypePtr> type_dict;
  type_dict.emplace("grad", grad_type);

  auto beta1_power_type = input_args[kInputIndex1]->GetType();
  auto beta2_power_type = input_args[kInputIndex2]->GetType();
  auto lr_type = input_args[kInputIndex3]->GetType();
  auto weight_decay_type = input_args[kInputIndex4]->GetType();
  auto beta1_type = input_args[kInputIndex5]->GetType();
  auto beta2_type = input_args[kInputIndex6]->GetType();
  auto epsilon_type = input_args[kInputIndex7]->GetType();
  type_dict.emplace("beta1_power", beta1_power_type);
  type_dict.emplace("beta2_power", beta2_power_type);
  type_dict.emplace("lr", lr_type);
  type_dict.emplace("weight_decay", weight_decay_type);
  type_dict.emplace("beta1", beta1_type);
  type_dict.emplace("beta2", beta2_type);
  type_dict.emplace("epsilon", epsilon_type);

  auto amsgrad_opt = GetScalarValue<bool>(input_args[kAmsgradIndex]->GetValue());
  if (amsgrad_opt.has_value() && amsgrad_opt.value()) {
    const auto &max_grad_norm_type = input_args[kMaxGradNormIndex]->GetType();
    if (MS_UNLIKELY(max_grad_norm_type->isa<TypeNone>())) {
      MS_EXCEPTION(ValueError) << "For " << primitive->name()
                               << ", when amsgrad is true, max_grad_norm should not be None.";
    }
    type_dict.emplace("max_grad_norm", max_grad_norm_type);
  }

  CheckAndConvertUtils::CheckTensorTypeSame(type_dict, grad_types, prim_name);
}

BaseShapePtr EmbeddingApplyAdamWFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  CheckInputShapes(primitive, input_args);
  return std::make_shared<abstract::TensorShape>(ShapeVector{});
}

TypePtr EmbeddingApplyAdamWFuncImpl::InferType(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  CheckInputTypes(primitive, input_args);
  return kInt32;
}
}  // namespace ops
}  // namespace mindspore
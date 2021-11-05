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

#include "ops/grad/eig_grad.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr EigGradInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto compute_v = GetValue<bool>(primitive->GetAttr("eigenvectors"));
  if (!compute_v) {
    MS_EXCEPTION(ValueError) << "Cannot compute backward pass without eigenvectors";
  }
  auto valgrad = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex0);
  auto vecgrad = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex1);
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex2);
  auto val = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex3);
  auto vec = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, kInputIndex4);
  auto valgrad_shape = valgrad->shape();
  auto vecgrad_shape = vecgrad->shape();
  auto x_shape = x->shape();
  auto val_shape = val->shape();
  auto vec_shape = vec->shape();
  MS_EXCEPTION_IF_NULL(valgrad_shape);
  MS_EXCEPTION_IF_NULL(vecgrad_shape);
  MS_EXCEPTION_IF_NULL(x_shape);
  MS_EXCEPTION_IF_NULL(val_shape);
  MS_EXCEPTION_IF_NULL(vec_shape);
  auto const &valgrad_shape_list = valgrad_shape->shape();
  auto const &vecgrad_shape_list = vecgrad_shape->shape();
  auto const &x_shape_list = x_shape->shape();
  auto const &val_shape_list = val_shape->shape();
  auto const &vec_shape_list = vec_shape->shape();
  const size_t valgrad_rank = valgrad_shape_list.size();
  const size_t vecgrad_rank = vecgrad_shape_list.size();
  const size_t x_rank = x_shape_list.size();
  const size_t val_rank = val_shape_list.size();
  const size_t vec_rank = vec_shape_list.size();
  if (valgrad_rank != 2 || vecgrad_rank != 2 || x_rank != 2 ||
      val_rank != 2 || vec_rank != 2) {
    MS_EXCEPTION(ValueError) << "All the input tensors should be rank 2";
  }
  if (x_shape_list[0] != x_shape_list[1]) {
    MS_EXCEPTION(ValueError) << "input x should be a square";
  }
  const int32_t n = x_shape_list[0];
  if (vecgrad_shape_list[0] != n || vecgrad_shape_list[1] != n ||
      vec_shape_list[0] != n || vec_shape_list[1] != n) {
    MS_EXCEPTION(ValueError) << "the shape of eigenvectors and eigenvectors' gradient "
                             << "should be the same as the shape of input x";
  }
  if (valgrad_shape_list[0] != n || valgrad_shape_list[1] != 2 ||
      val_shape_list[0] != n || val_shape_list[1] != 2) {
    MS_EXCEPTION(ValueError) << "the shape of eigenvalues and eigenvalues' gradient "
                             << "should be n × 2";
  }
  return std::make_shared<abstract::Shape>(x_shape_list);
}

TypePtr EigGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
    MS_LOG(EXCEPTION) << "nullptr";
  }
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  std::map<std::string, TypePtr> args;
  args.emplace("eigen_values_grad", input_args[kInputIndex0]->BuildType());
  args.emplace("eigen_vectors_grad", input_args[kInputIndex1]->BuildType());
  args.emplace("x", input_args[kInputIndex2]->BuildType());
  args.emplace("eigen_values", input_args[kInputIndex3]->BuildType());
  args.emplace("eigen_vectors", input_args[kInputIndex4]->BuildType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, op_name);
  return input_args[kInputIndex0]->BuildType();
}
}  // namespace

AbstractBasePtr EigGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  const int64_t input_num = 5;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, op_name);
  auto infer_type = EigGradInferType(primitive, input_args);
  auto infer_shape = EigGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(EigGrad, prim::kPrimEigGrad, EigGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

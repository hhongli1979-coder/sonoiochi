/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "ops/ops_func_impl/cholesky_grad.h"
#include "ops/op_utils.h"
#include "mindspore/core/utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr CholeskyGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kIndex1]);
  auto grad_shape = input_args[kIndex0]->GetShape();
  auto x_shape = input_args[kIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(grad_shape);
  MS_EXCEPTION_IF_NULL(x_shape);

  MS_LOG(ERROR) << "========== input_args[kIndex0]: " << input_args[kIndex0]->ToString();
  MS_LOG(ERROR) << "========== grad_shape->type_name(): " << grad_shape->type_name();
  MS_LOG(ERROR) << "========== x_shape->type_name(): " << x_shape->type_name();
  const auto grad_shape_vec = grad_shape->GetShapeVector();
  MS_LOG(ERROR) << "========== : ";
  const auto x_shape_vec = x_shape->GetShapeVector();
  MS_LOG(ERROR) << "========== : ";
  MS_LOG(ERROR) << "========== grad_shape_vec: " << grad_shape_vec << "x_shape_vec: " << x_shape_vec;
  if (MS_UNLIKELY((IsDynamic(grad_shape_vec) && !IsDynamic(x_shape_vec)) ||
                  (IsDynamicRank(grad_shape_vec) && !IsDynamicRank(x_shape_vec)))) {
    return x_shape;
  }
  auto prim_name = primitive->name();
  auto x_dims = x_shape_vec.size();
  auto grad_dims = grad_shape_vec.size();
  size_t kLastDimIndex = x_dims - 1;
  size_t kSecondToLastDimIndex = x_dims - 2;
  if (x_dims != grad_dims) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", x and grad should have same dims, but got" << x_dims
                             << " and " << grad_dims << ".";
  }
  if (x_shape_vec[kLastDimIndex] != x_shape_vec[kSecondToLastDimIndex]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", x's last two dim size should be same, but got"
                             << x_shape_vec[kSecondToLastDimIndex] << " and " << x_shape_vec[kLastDimIndex] << ".";
  }
  if (grad_shape_vec[kLastDimIndex] != grad_shape_vec[kSecondToLastDimIndex]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", grad's last two dim size should be same, but got"
                             << grad_shape_vec[kSecondToLastDimIndex] << " and " << grad_shape_vec[kLastDimIndex]
                             << ".";
  }
  if (grad_shape_vec[kLastDimIndex] != x_shape_vec[kLastDimIndex]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << "x and grad's last dim size should be same, but got"
                             << x_shape_vec[kLastDimIndex] << " and " << grad_shape_vec[kLastDimIndex] << ".";
  }
  return grad_shape;
}

TypePtr CholeskyGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  // MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  // auto x_type = input_args[kIndex0]->GetType();
  // MS_EXCEPTION_IF_NULL(x_type);
  // return x_type;
  auto prim_name = primitive->name();
  auto x_type = input_args[kIndex0]->GetType();
  auto grad_type = input_args[kIndex1]->GetType();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  std::map<std::string, TypePtr> args;
  (void)args.emplace("x", x_type);
  (void)args.emplace("grad", grad_type);
  return CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
}
}  // namespace ops
}  // namespace mindspore

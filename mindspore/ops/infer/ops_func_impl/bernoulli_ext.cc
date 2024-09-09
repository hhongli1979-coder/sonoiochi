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
#include "infer/ops_func_impl/bernoulli_ext.h"
#include <utility>
#include <memory>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ir/dtype.h"
#include "mindspore/ops/op_def/op_name.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
//BaseShapePtr BernoulliExtFuncImpl::InferShape(const PrimitivePtr &primitive,
//                                              const std::vector<AbstractBasePtr> &input_args) const {
//  MS_EXCEPTION_IF_NULL(primitive);
//  return input_args[0]->GetShape();
//}
//
//TypePtr BernoulliExtFuncImpl::InferType(const PrimitivePtr &primitive,
//                                        const std::vector<AbstractBasePtr> &input_args) const {
//  MS_EXCEPTION_IF_NULL(primitive);
//  auto prim_name = primitive->name();
//  MS_EXCEPTION_IF_NULL(input_args[0]);
//  auto input_type = input_args[0]->GetType();
//  const std::set<TypePtr> types = {kFloat16, kFloat32, kFloat64, kBFloat16};
//  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", input_type, types, prim_name);
//  return input_type;
//}
//
//ShapeArray BernoulliExtFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
//  const auto &input_tensor = input_values[kInputIndex0]->cast<tensor::BaseTensorPtr>();
//  MS_EXCEPTION_IF_NULL(input_tensor);
//  return {input_tensor->shape()};
//}
//
//TypePtrList BernoulliExtFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
//  auto prim_name = primitive->name();
//  const auto &input_tensor = input_values[kInputIndex0]->cast<tensor::BaseTensorPtr>();
//  MS_EXCEPTION_IF_NULL(input_tensor);
//  const auto input_type = input_tensor->Dtype();
//  const auto &input_type_id = input_tensor->Dtype()->type_id();
//  const std::set<TypeId> types = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeBFloat16};
//  CheckAndConvertUtils::CheckTypeIdValid("input", input_type_id, types, prim_name);
//  return {input_tensor->Dtype()};
//}

const std::set<TypeId> valid_types = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeBFloat16};

ShapeArray BernoulliExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  std::cout << "General InferShape" << std::endl;
  MS_EXCEPTION_IF_NULL(input_infos[kInputIndex0]);
  return {input_infos[kIndex0]->GetShape()};
}

std::vector<TypeId> BernoulliExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                    const InferInfoPtrList &input_infos) const {
  std::cout << "General InferType" << std::endl;
  auto input_type = input_infos[kInputIndex0]->GetType();
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckTypeIdValid("input", input_type, valid_types, prim_name);
  return {input_type};
}

REGISTER_SIMPLE_INFER(kNameBernoulliExt, BernoulliExtFuncImpl)
}  // namespace ops
}  // namespace mindspore

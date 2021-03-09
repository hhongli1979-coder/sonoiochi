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
#include "ops/cast.h"
#include "abstract/param_validator.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
AbstractBasePtr CastInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("cast_infer", input_args.size(), kEqual, 2, prim_name);
  auto x = input_args[0];
  auto t = input_args[1];
  MS_EXCEPTION_IF_NULL(x);
  MS_EXCEPTION_IF_NULL(t);
  auto src_type = x->BuildType();
  auto dst_type = t->BuildValue();
  MS_EXCEPTION_IF_NULL(src_type);
  MS_EXCEPTION_IF_NULL(dst_type);
  std::set<TypePtr> src_valid_type = {TypeIdToType(kObjectTypeNumber), TypeIdToType(kObjectTypeTensorType)};
  std::set<TypePtr> dst_valid_type = {TypeIdToType(kObjectTypeNumber)};
  CheckAndConvertUtils::CheckSubClass("src_type", src_type, src_valid_type, prim_name);
  CheckAndConvertUtils::CheckSubClass("dst_type", dst_type->type(), dst_valid_type, prim_name);
  if (src_type->type_id() == kObjectTypeTensorType) {
    auto tensor_type = src_type->cast<TensorTypePtr>();
    MS_EXCEPTION_IF_NULL(tensor_type);
    src_type = tensor_type->element();
    MS_EXCEPTION_IF_NULL(src_type);
  }
  primitive->AddAttr("DstT", dst_type);
  primitive->AddAttr("SrcT", src_type);
  primitive->AddAttr("dst_type", dst_type);
  auto infer_shape = CheckAndConvertUtils::ConvertShapePtrToShape("infer_shape", x->BuildShape(), prim_name);
  auto infer_dtype = dst_type->type();
  auto ret = std::make_shared<abstract::AbstractTensor>(infer_dtype, infer_shape);
  return ret;
}
REGISTER_PRIMITIVE_EVAL_IMPL(Cast, prim::kPrimCast, CastInfer);
REGISTER_PRIMITIVE_C(kNameCast, Cast);
}  // namespace ops
}  // namespace mindspore

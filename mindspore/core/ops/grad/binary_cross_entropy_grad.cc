/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "ops/grad/binary_cross_entropy_grad.h"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/abstract_value.h"
#include "ops/primitive_c.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr BinaryCrossEntropyGradInferShape(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()),kEqual,input_num,prim_name);
  for(const auto &item : input_args){
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,0);
  auto y = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,1);
  auto doutput = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,2);
  auto weight = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,3);
  //(void)abstract::CheckShapeSame(prim_name, x, y);
  if (input_args[3]->BuildShape() != nullptr) {
    //(void)abstract::CheckShapeSame(prim_name, y, weight);
  }
  auto z = input_args[0]->BuildShape();
  MS_EXCEPTION_IF_NULL(z);
  auto shape_element = z->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape_element);
  return shape_element;
}

TypePtr BinaryCrossEntropyGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInteger("input number",SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto y = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  auto doutput = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,2);
  auto weight = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,3);
  auto x_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_type);
  auto y_type = input_args[1]->BuildType();
  MS_EXCEPTION_IF_NULL(y_type);
  auto doutput_type = input_args[2]->BuildType();
  MS_EXCEPTION_IF_NULL(doutput_type);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("y", y_type, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("doutput", doutput_type, valid_types, prim_name);
  if (input_args[3]->BuildType() != nullptr) {
    (void)abstract::CheckDtypeSame(prim_name, x, weight);
  }
  return x_type;
}
}  // namespace

void BinaryCrossEntropyGrad::Init(const Reduction &reduction) { set_reduction(reduction); }

void BinaryCrossEntropyGrad::set_reduction(const Reduction &reduction) {
  int64_t swi = reduction;
  (void)this->AddAttr(kReduction, MakeValue(swi));
}

Reduction BinaryCrossEntropyGrad::get_reduction() const {
  auto value_ptr = GetAttr(kReduction);
  return Reduction(GetValue<int64_t>(value_ptr));
}

AbstractBasePtr BinaryCrossEntropyGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  auto shape = BinaryCrossEntropyGradInferShape(primitive, input_args);
  auto type =  BinaryCrossEntropyGradInferType(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(BinaryCrossEntropyGrad, prim::kPrimBinaryCrossEntropyGrad, BinaryCrossEntropyGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore

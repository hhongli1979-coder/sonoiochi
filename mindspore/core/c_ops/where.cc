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

#include "c_ops/where.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "c_ops/op_utils.h"

namespace mindspore {
void Where::Init(const std::vector<bool> &condition) { this->set_condition(condition); }

void Where::set_condition(const std::vector<bool> &condition) { this->AddAttr(kCondition, MakeValue(condition)); }

std::vector<bool> Where::get_condition() const {
  auto value_ptr = this->GetAttr(kAxis);
  return GetValue<std::vector<bool>>(value_ptr);
}

//abstract::ShapePtr WhereInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {}
//
//TypePtr WhereInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {}
//
//AbstractBasePtr WhereInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
//                                const std::vector<AbstractBasePtr> &input_args) {
//  return std::make_shared<abstract::AbstractTensor>(WhereInferType(primitive, input_args),
//                                                    WhereInferShape(primitive, input_args)->shape());
//}
//
//REGISTER_PRIMITIVE_EVAL_IMPL(Where, prim::kPrimWhere, WhereInfer);
REGISTER_PRIMITIVE_C(kNameWhere, Where);
}  // namespace mindspore

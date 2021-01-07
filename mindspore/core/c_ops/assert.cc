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

#include <map>
#include <string>
#include <set>
#include <vector>
#include <memory>

#include "c_ops/assert.h"
#include "c_ops/op_utils.h"

namespace mindspore {
void Assert::Init(const int64_t summarize) { set_summarize(summarize); }

void Assert::set_summarize(const int64_t summarize) { this->AddAttr(kSummarize, MakeValue(summarize)); }

int64_t Assert::get_summarize() const {
  auto value_ptr = GetAttr(kSummarize);
  return GetValue<int64_t>(value_ptr);
}

namespace {
abstract::ShapePtr AssertInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto Assert_prim = primitive->cast<PrimAssertPtr>();
  MS_EXCEPTION_IF_NULL(Assert_prim);
  auto op_name = Assert_prim->name();
  auto condition = GetValue<std::vector<int64_t>>(input_args[0]->cast<abstract::AbstractTuplePtr>()->BuildValue());
  CheckAndConvertUtils::CheckInteger("condition's rank", condition.size(), kLessEqual, 1, op_name);
  if (condition.size() == 1) {
    CheckAndConvertUtils::CheckInteger("condition[0]", condition[0], kEqual, 1, op_name);
  }
  std::vector<int64_t> output_shape = {1};
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr AssertInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto Assert_prim = prim->cast<PrimAssertPtr>();
  MS_EXCEPTION_IF_NULL(Assert_prim);
  auto op_name = Assert_prim->name();
  TypePtr condition;
  if (!(input_args[0]->BuildType() == TypeIdToType(kObjectTypeTensorType))) {
    auto condition_value = GetValue<std::vector<bool>>(input_args[0]->BuildValue());
    if (typeid(condition_value[0]) == typeid(bool)) {
      condition = TypeIdToType(kNumberTypeBool);
    }
  } else {
    condition = input_args[0]->BuildType();
  }
  std::set<TypePtr> local_bool = {TypeIdToType(kNumberTypeBool)};
  std::map<std::string, TypePtr> args = {{"condition", condition}};
  CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args, local_bool, op_name);
  return TypeIdToType(kNumberTypeInt32);
}
}  // namespace

AbstractBasePtr AssertInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(AssertInferType(primitive, input_args),
                                                    AssertInferShape(primitive, input_args)->shape());
}

REGISTER_PRIMITIVE_EVAL_IMPL(Assert, prim::kPrimAssert, AssertInfer);
REGISTER_PRIMITIVE_C(kNameAssert, Assert);
}  // namespace mindspore

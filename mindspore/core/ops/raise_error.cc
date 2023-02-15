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

#include "ops/raise_error.h"
#include <set>
#include "utils/check_convert_utils.h"
#include "abstract/ops/op_infer.h"
#include "mindapi/src/helper.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
void RaiseError::set_error_type(const int64_t error_type) {
  (void)this->AddAttr(kErrorType, api::MakeValue(error_type));
}

int64_t RaiseError::get_error_type() const {
  auto value_ptr = this->GetAttr(kErrorType);
  return GetValue<int64_t>(value_ptr);
}

void RaiseError::set_string_value(const std::vector<std::string> &string_value) {
  (void)this->AddAttr(kStringValue, api::MakeValue(string_value));
}

void RaiseError::set_string_pos(const std::vector<int64_t> &string_pos) {
  (void)this->AddAttr(kStringPos, api::MakeValue(string_pos));
}

void RaiseError::set_value_type(const std::vector<int64_t> &value_type) {
  (void)this->AddAttr(kValueType, api::MakeValue(value_type));
}

void RaiseError::set_value_type_pos(const std::vector<int64_t> &value_type_pos) {
  (void)this->AddAttr(kValueTypePos, api::MakeValue(value_type_pos));
}

std::vector<std::string> RaiseError::get_string_value() const {
  auto value_ptr = this->GetAttr(kStringValue);
  return GetValue<std::vector<std::string>>(value_ptr);
}

std::vector<int64_t> RaiseError::get_string_pos() const {
  auto value_ptr = this->GetAttr(kStringPos);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> RaiseError::get_value_type() const {
  auto value_ptr = this->GetAttr(kValueType);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> RaiseError::get_value_type_pos() const {
  auto value_ptr = this->GetAttr(kValueTypePos);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

MIND_API_OPERATOR_IMPL(RaiseError, BaseOperator);

class RaiseErrorInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    ShapeVector shape = {1};
    return std::make_shared<abstract::Shape>(shape);
  }

  TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const override {
    return std::make_shared<TensorType>(kInt32);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(RaiseError, prim::kPrimRaiseError, RaiseErrorInfer, false);
}  // namespace ops
}  // namespace mindspore

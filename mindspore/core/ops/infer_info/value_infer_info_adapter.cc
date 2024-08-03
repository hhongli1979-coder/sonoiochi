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

#include "ops/infer_info/value_infer_info_adapter.h"
#include "abstract/abstract_value.h"
#include "utils/log_adapter.h"

namespace mindspore::ops {
ShapeVector ValueInferInfoAdapter::GetShape() {
  RETURN_IF_OPTIONAL_HAS_VALUE(shape_);
  if (MS_UNLIKELY(IsSequence())) {
    MS_LOG(EXCEPTION) << "Calling GetShape on a sequence, " << BaseDebugInfo();
  }
  if (MS_UNLIKELY(IsNone())) {
    MS_LOG(EXCEPTION) << "Calling GetShape on a None object, " << BaseDebugInfo();
  }
  if (value_->isa<tensor::Tensor>()) {
    auto tensor = value_->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    shape_ = tensor->shape();
  } else if (value_->isa<Scalar>()) {
    shape_ = {};
  } else {
    MS_LOG(EXCEPTION) << "Calling GetShape on unsupported value type '" << value_->type_name() << "',"
                      << BaseDebugInfo();
  }
  return shape_.value();
}

bool ValueInferInfoAdapter::IsDynamic() { return false; }

bool ValueInferInfoAdapter::IsDynamicRank() { return false; }

TypeId ValueInferInfoAdapter::GetType() {
  RETURN_IF_OPTIONAL_HAS_VALUE(type_);
  if (MS_UNLIKELY(IsSequence())) {
    MS_LOG(EXCEPTION) << "Calling GetType on a sequence, " << BaseDebugInfo();
  }
  if (MS_UNLIKELY(IsNone())) {
    MS_LOG(EXCEPTION) << "Calling GetType on a None object, " << BaseDebugInfo();
  }
  if (value_->isa<tensor::Tensor>()) {
    auto tensor = value_->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    type_ = tensor->data_type();
  } else if (value_->isa<Scalar>()) {
    auto type_ptr = value_->type();
    MS_EXCEPTION_IF_NULL(type_ptr);
    type_ = type_ptr->type_id();
  } else {
    MS_LOG(EXCEPTION) << "Calling GetType on unsupported value type, " << BaseDebugInfo();
  }
  return type_.value();
}

bool ValueInferInfoAdapter::IsNone() {
  RETURN_IF_OPTIONAL_HAS_VALUE(is_none_);
  is_none_ = value_ == mindspore::kNone;
  return is_none_.value();
}

bool ValueInferInfoAdapter::IsSequence() {
  RETURN_IF_OPTIONAL_HAS_VALUE(is_sequence_);
  is_sequence_ = value_->isa<ValueSequence>();
  return is_sequence_.value();
}

std::vector<InferInfoPtr> ValueInferInfoAdapter::GetSequenceElements() {
  if (MS_UNLIKELY(!IsSequence())) {
    MS_LOG(EXCEPTION) << "Calling GetSequenceElements on a non-sequence, " << BaseDebugInfo();
  }
  auto value_sequence = value_->cast<ValueSequencePtr>();
  MS_EXCEPTION_IF_NULL(value_sequence);
  auto elements = value_sequence->value();
  std::vector<InferInfoPtr> infer_infos;
  for (auto &element : elements) {
    infer_infos.push_back(std::make_shared<ValueInferInfoAdapter>(element, op_type_, idx_));
  }
  return infer_infos;
}

bool ValueInferInfoAdapter::IsDynamicSequence() { return false; }

TypeId ValueInferInfoAdapter::GetDynamicSequenceType() {
  MS_LOG(EXCEPTION) << "Calling GetDynamicSequenceType on a non-dynamic sequence, " << BaseDebugInfo();
}

ShapeVector ValueInferInfoAdapter::GetDynamicSequenceShape() {
  MS_LOG(EXCEPTION) << "Calling GetDynamicSequenceShape on a non-dynamic sequence, " << BaseDebugInfo();
}

const ValuePtr ValueInferInfoAdapter::GetValuePtr() { return value_; }

std::string ValueInferInfoAdapter::BaseDebugInfo() {
  RETURN_IF_OPTIONAL_HAS_VALUE(base_debug_info_);
  base_debug_info_ = "op type: " + op_type_ + ", input index: " + std::to_string(idx_);
  return base_debug_info_.value();
}
}  // namespace mindspore::ops
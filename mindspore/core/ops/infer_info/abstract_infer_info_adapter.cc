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

#include "ops/infer_info/abstract_infer_info_adapter.h"
#include "abstract/abstract_value.h"
#include "utils/log_adapter.h"
#include "ops/op_utils.h"

namespace mindspore::ops {
BaseShapePtr AbstractInferInfoAdapter::GetShapePtr() {
  RETURN_IF_OPTIONAL_HAS_VALUE(shape_ptr_);
  shape_ptr_ = abs_->GetShape();
  MS_EXCEPTION_IF_NULL(shape_ptr_.value());
  return shape_ptr_.value();
}

ShapeVector AbstractInferInfoAdapter::GetShape() { return GetShapePtr()->GetShapeVector(); }

bool AbstractInferInfoAdapter::IsDynamic() { return GetShapePtr()->IsDynamic(); }

bool AbstractInferInfoAdapter::IsDynamicRank() { return GetShapePtr()->IsDimUnknown(); }

TypePtr AbstractInferInfoAdapter::GetTypePtr() {
  RETURN_IF_OPTIONAL_HAS_VALUE(type_ptr_);
  type_ptr_ = abs_->GetType();
  MS_EXCEPTION_IF_NULL(type_ptr_.value());
  return type_ptr_.value();
}

TypeId AbstractInferInfoAdapter::GetType() {
  if (MS_UNLIKELY(IsSequence())) {
    MS_LOG(EXCEPTION) << "Calling GetType on a sequence, " << BaseDebugInfo();
  }
  if (MS_UNLIKELY(IsNone())) {
    MS_LOG(EXCEPTION) << "Calling GetType on a None object, " << BaseDebugInfo();
  }
  TypeId type;
  auto type_ptr = GetTypePtr();
  if (type_ptr->isa<TensorType>()) {
    auto tensor_type = type_ptr->cast<TensorTypePtr>();
    type = tensor_type->element()->type_id();
  } else if (type_ptr->isa<Number>()) {
    type = type_ptr->type_id();
  } else {
    MS_LOG(EXCEPTION) << "Calling GetType on unsupported value type '" << type_ptr->type_name() << "',"
                      << BaseDebugInfo();
  }
  return type;
}

bool AbstractInferInfoAdapter::IsNone() {
  RETURN_IF_OPTIONAL_HAS_VALUE(is_none_);
  is_none_ = abs_->isa<None>();
  return is_none_.value();
}

bool AbstractInferInfoAdapter::IsSequence() {
  RETURN_IF_OPTIONAL_HAS_VALUE(is_sequence_);
  is_sequence_ = abs_->isa<abstract::AbstractSequence>();
  return is_sequence_.value();
}

bool AbstractInferInfoAdapter::IsDynamicSequence() {
  RETURN_IF_OPTIONAL_HAS_VALUE(is_dynamic_seq_);
  if (!IsSequence()) {
    MS_LOG(EXCEPTION) << "Calling IsDynamicSequence on a non-sequence, " << BaseDebugInfo();
  }
  auto tuple_ptr = GetTypePtr()->cast<TuplePtr>();
  MS_EXCEPTION_IF_NULL(tuple_ptr);
  is_dynamic_seq_ = tuple_ptr->dynamic_len();
  return is_dynamic_seq_.value();
}

InferInfoPtrList AbstractInferInfoAdapter::GetSequenceElements() { return {}; }

TypeId AbstractInferInfoAdapter::GetDynamicSequenceType() {
  if (!IsDynamicSequence()) {
    MS_LOG(EXCEPTION) << "Calling GetDynamicSequenceElement on a non-dynamic-sequence, " << BaseDebugInfo();
  }
  auto tuple_ptr = GetTypePtr()->cast<TuplePtr>();
  if (!tuple_ptr) {
    MS_LOG(EXCEPTION) << "Cast to tuple type failed for a dynamic sequence," << BaseDebugInfo();
  }
  auto dynamic_element_type = tuple_ptr->dynamic_element_type();
  MS_EXCEPTION_IF_NULL(dynamic_element_type);
  return dynamic_element_type->type_id();
}

ShapeVector AbstractInferInfoAdapter::GetDynamicSequenceShape() {
  if (!IsDynamicSequence()) {
    MS_LOG(EXCEPTION) << "Calling GetDynamicSequenceElement on a non-dynamic-sequence, " << BaseDebugInfo();
  }
  auto dynamic_sequence_shape_ptr = GetShapePtr()->cast<abstract::DynamicSequenceShapePtr>();
  MS_EXCEPTION_IF_NULL(dynamic_sequence_shape_ptr);
  auto element_shape_ptr = dynamic_sequence_shape_ptr->element_shape();
  MS_EXCEPTION_IF_NULL(element_shape_ptr);
  return element_shape_ptr->GetShapeVector();
}

const ValuePtr AbstractInferInfoAdapter::GetValuePtr() {
  RETURN_IF_OPTIONAL_HAS_VALUE(value_);
  value_ = abs_->GetValue();
  MS_EXCEPTION_IF_NULL(value_);
  return value_.value();
}

std::string AbstractInferInfoAdapter::BaseDebugInfo() {
  RETURN_IF_OPTIONAL_HAS_VALUE(base_debug_info_);
  base_debug_info_ = "op type: " + op_type_ + ", input index: " + std::to_string(idx_);
  return base_debug_info_.value();
}
}  // namespace mindspore::ops
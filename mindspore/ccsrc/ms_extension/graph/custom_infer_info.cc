/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "ms_extension/graph/custom_infer_info.h"

namespace ms {

CustomInferInfo::CustomInferInfo(InferInfoPtr &impl) : impl_(std::move(impl)) { MS_EXCEPTION_IF_NULL(impl_); }

ShapeVector CustomInferInfo::GetShape() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->GetShape();
}

bool CustomInferInfo::IsDynamic() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->IsDynamic();
}

bool CustomInferInfo::IsDynamicRank() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->IsDynamicRank();
}

TypeId CustomInferInfo::GetType() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->GetType();
}

bool CustomInferInfo::IsNone() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->IsNone();
}

bool CustomInferInfo::IsSequence() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->IsSequence();
}

bool CustomInferInfo::IsDynamicSequence() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->IsDynamicSequence();
}

std::vector<InferInfoPtr> CustomInferInfo::GetSequenceElements() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->GetSequenceElements();
}

InferInfoPtr CustomInferInfo::GetDynamicSequenceElement() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->GetDynamicSequenceElement();
}

std::string CustomInferInfo::DebugInfo() const {
  MS_EXCEPTION_IF_NULL(impl_);
  return impl_->DebugInfo();
}

}  // namespace ms
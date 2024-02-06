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
#include <memory>
#include "plugin/device/ascend/kernel/internal/paged_attention.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"
namespace mindspore {
namespace kernel {
internal::OpParamPtr InternalPagedAttention::CreateOpParam(const std::vector<KernelTensor *> &inputs,
                                                           const std::vector<KernelTensor *> &outputs) {
  internal::OpParamPtr param_ptr = std::make_shared<internal::OpParam>();
  param_ptr->opId = internal::OpId::PagedAttention;
  internal::MixParam paged_attention_param;

  paged_attention_param.mixType = internal::MixParam::MixType::MIX_PAGED_ATTENTION_ND;
  paged_attention_param.maskType = internal::MixParam::MaskType::MASK_TYPE_NORM;
  paged_attention_param.kvHead = static_cast<int32_t>(GetValue<int64_t>(primitive_->GetAttr("kv_head_num")));
  paged_attention_param.headSize = static_cast<int32_t>(GetValue<int64_t>(primitive_->GetAttr("head_num")));
  paged_attention_param.tor = GetValue<float>(primitive_->GetAttr("scale_value"));

  param_ptr->specificParam = paged_attention_param;
  return param_ptr;
}

void InternalPagedAttention::SetInOutIdx() {
  inputsIdxMap_[0] = 0;
  inputsIdxMap_[1] = 1;
  inputsIdxMap_[2] = 2;
  inputsIdxMap_[3] = 3;
  inputsIdxMap_[4] = 4;
  outputsIdxMap_[0] = 0;
}

int InternalPagedAttention::Build(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto param = CreateOpParam(inputs, outputs);
  impl_ = internal::CreateInternalKernelImpl(param);

  // abstract validation info from inputs
  internal::ValidateInfo info;
  info.input_num_ = inputsIdxMap_.size();
  info.output_num_ = outputsIdxMap_.size();
  for (auto iter = inputsIdxMap_.begin(); iter != inputsIdxMap_.end(); iter++) {
    info.input_dtype_.emplace_back(InternalKernelUtils::ToInternalDType(inputs[iter->first]->dtype_id()));
    info.input_format_.emplace_back(InternalKernelUtils::ToInternalFormat(inputs[iter->first]->format()));
  }
  for (auto iter = outputsIdxMap_.begin(); iter != outputsIdxMap_.end(); iter++) {
    info.output_dtype_.emplace_back(InternalKernelUtils::ToInternalDType(outputs[iter->first]->dtype_id()));
    info.output_format_.emplace_back(InternalKernelUtils::ToInternalFormat(outputs[iter->first]->format()));
  }
  impl_->Init(info);
  for (auto iter = inputsIdxMap_.begin(); iter != inputsIdxMap_.end(); iter++) {
    InternalKernelUtils::ToInternalTensor(inputs_[iter->second], inputs[iter->first]);
    std::vector<int64_t> q_shape = inputs[iter->first]->GetShapeVector();
    if(iter->second==0 && q_shape[1]==1){
      int64_t head_num = GetValue<int64_t>(primitive_->GetAttr("head_num"));
      std::vector<int64_t> re_shape(3);
      re_shape[0] = q_shape[0];
      re_shape[1] = head_num;
      re_shape[1] = q_shape[2]/head_num;
      inputs_[iter->second]->desc.dims = internal::VecToSVec<int64_t>(re_shape);
    }
  }
  impl_->SetInputs(inputs_);

  return 0;
}


MS_INTERNAL_KERNEL_FACTORY_REG(PagedAttention, InternalPagedAttention);
}  // namespace kernel
}  // namespace mindspore

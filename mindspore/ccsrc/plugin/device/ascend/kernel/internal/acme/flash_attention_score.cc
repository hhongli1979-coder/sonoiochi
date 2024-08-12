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

#include "plugin/device/ascend/kernel/internal/acme/flash_attention_score.h"

#include <memory>
#include "kernel/kernel.h"
#include "plugin/device/ascend/kernel/internal/acme/acme_helper.h"

namespace mindspore {
namespace kernel {
template <typename DTYPE>
auto AcmeFlashAttentionScore::GetInputOrAttrValue(const std::string &name, const size_t index) {
  return primitive_->HasAttr(name) ? GetValue<DTYPE>(primitive_->GetAttr(name))
                                   : ms_inputs_[index]->GetValueWithCheck<DTYPE>();
}

acme::AcmeOpPtr AcmeFlashAttentionScore::CreateKernel(const acme::InputsImmutableInfoList &inputs_ii,
                                                      const acme::OutputsImmutableInfoList &outputs_ii,
                                                      const std::vector<KernelTensor *> &ms_inputs,
                                                      const std::vector<KernelTensor *> &ms_outputs) {
  ms_inputs_ = ms_inputs;
  if (ms_inputs_.size() <= kIndex17) {
    MS_LOG(EXCEPTION) << "For op " << kernel_name_ << ", inputs number should be larger than " << kIndex17;
  }

  acme::FlashAttentionScoreParam param;
  param.mask_dtype = TransAcmeDataType(ms_inputs[kIndex6]->dtype_id());
  param.mask_dims = ms_inputs[kIndex6]->GetShapeVector();
  param.head_num = GetInputOrAttrValue<int64_t>("head_num", kIndex10);
  param.tor = GetInputOrAttrValue<float>("scale_value", kIndex12);
  param.pre_tokens = GetInputOrAttrValue<int64_t>("pre_tokens", kIndex13);
  param.next_tokens = GetInputOrAttrValue<int64_t>("next_tokens", kIndex14);
  param.inner_precise = GetInputOrAttrValue<int64_t>("inner_precise", kIndex15);
  param.sparse_mode = GetInputOrAttrValue<int64_t>("sparse_mode", kIndex17);
  return acme::CreateFlashAttentionScoreOp(inputs_ii, outputs_ii, param, acme::kAcmeFlashAttentionScoreOpName);
}

MS_ACME_KERNEL_FACTORY_REG(FlashAttentionScore, acme::kAcmeFlashAttentionScoreOpName, AcmeFlashAttentionScore);
}  // namespace kernel
}  // namespace mindspore

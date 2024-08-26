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

#include "plugin/device/ascend/kernel/internal/acme/paged_attention_mask.h"

#include <memory>
#include "kernel/kernel.h"
#include "plugin/device/ascend/kernel/internal/acme/paged_attention.h"

namespace mindspore {
namespace kernel {
acme::AcmeOpPtr AcmePagedAttentionMask::CreateKernel(const acme::InputsImmutableInfoList &inputs_ii,
                                                     const acme::OutputsImmutableInfoList &outputs_ii,
                                                     const std::vector<KernelTensor *> &ms_inputs,
                                                     const std::vector<KernelTensor *> &ms_outputs) {
  if (ms_inputs.size() <= kIndex10) {
    MS_LOG(EXCEPTION) << "For op " << kernel_name_ << ", inputs number should be larger than " << kIndex10
                      << ", but got " << ms_inputs.size();
  }
  acme::PagedAttentionParam param;
  param.head_num = static_cast<int32_t>(ms_inputs[kIndex8]->GetValueWithCheck<int64_t>());
  param.tor = ms_inputs[kIndex9]->GetValueWithCheck<float>();
  param.kv_head_num = static_cast<int32_t>(ms_inputs[kIndex10]->GetValueWithCheck<int64_t>());
  param.mask_type = acme::PagedAttentionParam::MaskType::kMaskTypeAlibi;

  SetSeqLenVectorFromLLMManager(&kv_seq_len_, &q_seq_len_);
  for (const auto &item : kv_seq_len_) {
    (void)param.kv_seq_len.emplace_back(item);
  }
  for (const auto &item : q_seq_len_) {
    (void)param.q_seq_len.emplace_back(item);
  }

  return acme::CreatePagedAttentionOp(inputs_ii, outputs_ii, param, acme::kAcmePagedAttentionOpName);
}

bool AcmePagedAttentionMask::IsNeedRecreate(const std::vector<KernelTensor *> &inputs,
                                            const std::vector<KernelTensor *> &outputs) {
  // (todo) if q_seq_len_ or kv_seq_len_ changed , need to recreate
  return true;
}

uint64_t AcmePagedAttentionMask::GenerateTilingKey(const std::vector<KernelTensor *> &inputs) {
  // User defined CacheKey, the inputs should include all the factors which will affect tiling result.
  return AcmeTilingCache::GenerateKey(kernel_name_, inputs, q_seq_len_, kv_seq_len_);
}

MS_ACME_KERNEL_FACTORY_REG(PagedAttentionMask, acme::kAcmePagedAttentionOpName, AcmePagedAttentionMask);
REG_MS_TO_INTERNAL_IN_TENSOR_IDX_MAP(PagedAttentionMask, INPUT_NUM_8, INDEX_0, INDEX_1, INDEX_2, INDEX_3, INDEX_4,
                                     INDEX_5, INDEX_6, INDEX_7);
REG_MS_TO_INTERNAL_OUT_TENSOR_IDX_MAP(PagedAttentionMask, OUTPUT_NUM_1, INDEX_0);
}  // namespace kernel
}  // namespace mindspore

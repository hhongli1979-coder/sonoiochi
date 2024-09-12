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
#include "utils/llm_manager.h"
#include "utils/ms_context.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"

namespace mindspore {
namespace kernel {
bool AcmeFlashAttentionScore::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto &enable_op_list = ms_context->ms_internal_enable_custom_kernel_list();
  enable_custom_fa_ = (std::find(enable_op_list.begin(), enable_op_list.end(), kernel_name_) != enable_op_list.end());
  auto &llm_manager = LLMManager::GetInstance();
  llm_manager.add_force_resize_kernel(kernel_name_);
  MS_LOG(INFO) << "Force op '" << kernel_name_ << "' to be resized to update op param 'seq_len'";
  return AcmeKernelMod::Init(inputs, outputs);
}

acme::AcmeOpPtr AcmeFlashAttentionScore::CreateKernel(const acme::InputsImmutableInfoList &inputs_ii,
                                                      const acme::OutputsImmutableInfoList &outputs_ii,
                                                      const std::vector<KernelTensor *> &ms_inputs,
                                                      const std::vector<KernelTensor *> &ms_outputs) {
  if (ms_inputs.size() <= kIndex17) {
    MS_LOG(EXCEPTION) << "For op " << kernel_name_ << ", inputs number should be larger than " << kIndex17
                      << ", but got " << ms_inputs.size();
  }
  acme::FlashAttentionScoreParam param;
  param.mask_dtype = TransAcmeDataType(ms_inputs[kIndex6]->dtype_id());
  param.mask_dims = ms_inputs[kIndex6]->GetShapeVector();
  param.head_num = static_cast<int32_t>(ms_inputs[kIndex10]->GetValueWithCheck<int64_t>());
  param.tor = ms_inputs[kIndex12]->GetValueWithCheck<float>();
  param.pre_tokens = static_cast<int32_t>(ms_inputs[kIndex13]->GetValueWithCheck<int64_t>());
  param.next_tokens = static_cast<int32_t>(ms_inputs[kIndex14]->GetValueWithCheck<int64_t>());
  param.inner_precise = static_cast<int32_t>(ms_inputs[kIndex15]->GetValueWithCheck<int64_t>());
  param.input_layout = static_cast<int32_t>(ms_inputs[kIndex16]->GetValueWithCheck<int64_t>());
  param.sparse_mode = static_cast<int32_t>(ms_inputs[kIndex17]->GetValueWithCheck<int64_t>());

  if (!enable_custom_fa_) {
    GetSeqLenFromGraphInputOrEnv(kernel_name_, "batch_valid_length", "MS_INTERNAL_FA_Q_SEQ_LEN", &q_seq_len_);
    GetSeqLenFromGraphInputOrEnv(kernel_name_, "batch_valid_length", "MS_INTERNAL_FA_KV_SEQ_LEN", &kv_seq_len_);

    for (const auto &item : q_seq_len_) {
      (void)param.q_seq_len.emplace_back(item);
    }

    for (const auto &item : kv_seq_len_) {
      (void)param.kv_seq_len.emplace_back(item);
    }
  }

  return acme::CreateFlashAttentionScoreOp(inputs_ii, outputs_ii, param, acme::kAcmeFlashAttentionScoreOpName);
}

bool AcmeFlashAttentionScore::IsNeedRecreate(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
  // (todo) if q_seq_len_ or kv_seq_len_ changed , need to recreate
  return true;
}

uint64_t AcmeFlashAttentionScore::GenerateTilingKey(const std::vector<KernelTensor *> &inputs) {
  // User defined CacheKey, the inputs should include all the factors which will affect tiling result.
  return AcmeTilingCache::GenerateKey(kernel_name_, inputs, q_seq_len_, kv_seq_len_);
}

REG_MS_TO_INTERNAL_IN_TENSOR_IDX_MAP(FlashAttentionScore, INPUT_NUM_5, INDEX_0, INDEX_1, INDEX_2, INDEX_3, INDEX_6);
REG_MS_TO_INTERNAL_OUT_TENSOR_IDX_MAP(FlashAttentionScore, OUTPUT_NUM_1, INDEX_3);
}  // namespace kernel
}  // namespace mindspore

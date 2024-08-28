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

#include "plugin/device/ascend/kernel/internal/acme/paged_attention.h"

#include <memory>
#include "kernel/kernel.h"
#include "utils/llm_manager.h"

namespace mindspore {
namespace kernel {
inline void SplitStringToNum(const std::string &str, char delim, std::vector<int32_t> *output_list) {
  std::stringstream ss(str);
  std::string item;
  while (std::getline(ss, item, delim)) {
    if (!item.empty() && std::all_of(item.begin(), item.end(), ::isdigit)) {
      (void)output_list->emplace_back(std::stoi(item));
    }
  }
}

acme::AcmeOpPtr AcmePagedAttention::CreateKernel(const acme::InputsImmutableInfoList &inputs_ii,
                                                 const acme::OutputsImmutableInfoList &outputs_ii,
                                                 const std::vector<KernelTensor *> &ms_inputs,
                                                 const std::vector<KernelTensor *> &ms_outputs) {
  if (ms_inputs.size() <= INPUT_NUM_9) {  // this check includes pa_mask
    MS_LOG(EXCEPTION) << "For op " << kernel_name_ << ", inputs number should be larger than " << INPUT_NUM_9
                      << ", but got " << ms_inputs.size();
  }
  acme::PagedAttentionParam param;
  param.head_num = static_cast<int32_t>(ms_inputs[kIndex11]->GetValueWithCheck<int64_t>());
  param.tor = ms_inputs[kIndex12]->GetValueWithCheck<float>();
  param.kv_head_num = static_cast<int32_t>(ms_inputs[kIndex13]->GetValueWithCheck<int64_t>());
  auto &llm_manager = LLMManager::GetInstance();
  // set kv_seq_len with llm_manager's round_up_max_seq_length
  kv_seq_len_ = llm_manager.get_current_batch_valid_length();
  // reset kv_seq_len with env value if exists
  std::string kv_seq_len_env = common::GetEnv("MS_INTERNAL_KV_SEQ_LEN");
  if (!kv_seq_len_env.empty()) {
    kv_seq_len_.clear();
    SplitStringToNum(kv_seq_len_env, ',', &kv_seq_len_);
  }
  for (const auto &item : kv_seq_len_) {
    (void)param.kv_seq_len.emplace_back(item);
  }
  MS_LOG(INFO) << "For op PagedAttention, set param.kvSeqlen = " << kv_seq_len_;

  // set q_seq_len with llm_manager's query_seq_length
  q_seq_len_ = llm_manager.get_current_query_seq_length();
  // reset q_seq_len with env value if exists
  std::string q_seq_len_env = common::GetEnv("MS_INTERNAL_Q_SEQ_LEN");
  if (!q_seq_len_env.empty()) {
    q_seq_len_.clear();
    SplitStringToNum(q_seq_len_env, ',', &q_seq_len_);
  }
  for (const auto &item : q_seq_len_) {
    (void)param.q_seq_len.emplace_back(item);
  }
  MS_LOG(INFO) << "For op PagedAttention, set param.q_seq_len = " << q_seq_len_;

  return acme::CreatePagedAttentionOp(inputs_ii, outputs_ii, param, acme::kAcmePagedAttentionOpName);
}

bool AcmePagedAttention::IsNeedRecreate(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  // (todo) if q_seq_len_ or kv_seq_len_ changed , need to recreate
  return true;
}

uint64_t AcmePagedAttention::GenerateTilingKey(const std::vector<KernelTensor *> &inputs) {
  // User defined CacheKey, the inputs should include all the factors which will affect tiling result.
  return AcmeTilingCache::GenerateKey(kernel_name_, inputs, q_seq_len_, kv_seq_len_);
}

MS_ACME_KERNEL_FACTORY_REG(PagedAttention, acme::kAcmePagedAttentionOpName, AcmePagedAttention);
REG_MS_TO_INTERNAL_IN_TENSOR_IDX_MAP(PagedAttention, INPUT_NUM_11,
                                     INDEX_0,   // query
                                     INDEX_1,   // key_cache
                                     INDEX_2,   // value_cache
                                     INDEX_3,   // block_tables
                                     INDEX_4,   // context_lens
                                     INDEX_10,  // attn_mask
                                     INDEX_5,   // antiquant_scale1
                                     INDEX_6,   // antiquant_offset1
                                     INDEX_7,   // antiquant_scale2
                                     INDEX_8,   // antiquant_offset2
                                     INDEX_9    // alibi_mask
);
REG_MS_TO_INTERNAL_OUT_TENSOR_IDX_MAP(PagedAttention, OUTPUT_NUM_1, INDEX_0);
}  // namespace kernel
}  // namespace mindspore

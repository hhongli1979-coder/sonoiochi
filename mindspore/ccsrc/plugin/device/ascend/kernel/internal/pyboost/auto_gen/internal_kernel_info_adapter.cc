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
#include "plugin/device/ascend/kernel/internal/pyboost/auto_gen/internal_kernel_info_adapter.h"

#include <string>
#include <utility>
#include <vector>
#include <unordered_map>

namespace mindspore {
namespace kernel {
void InternalApplyRotaryPosEmbKernelInfoAdapter::CreateKernelInfo(const std::string &kernel_name) {
  if (kernel_info_ != nullptr) {
    return;
  }
  if (Factory<InternalKernelInfo>::Instance().IsRegistered(kernel_name)) {
    MS_LOG(INFO) << "Supported by Internal Op: " << kernel_name;
    kernel_info_ =
      std::dynamic_pointer_cast<ApplyRotaryPosEmb>(Factory<InternalKernelInfo>::Instance().Create(kernel_name));
  }
  if (kernel_info_ == nullptr) {
    MS_LOG(EXCEPTION) << "Internal can't find Op[" << kernel_name << "]";
    return;
  }
}

void InternalApplyRotaryPosEmbKernelInfoAdapter::InternalKernelCall(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &query_tensor, const mindspore::tensor::TensorPtr &key_tensor, const mindspore::tensor::TensorPtr &cos_tensor, const mindspore::tensor::TensorPtr &sin_tensor, const mindspore::tensor::TensorPtr &position_ids_tensor, const int64_t &cos_format_imm) {
  auto kernel_name = op->primitive()->name();
  CreateKernelInfo(kernel_name);
  auto op_key = CalcInternalOpApiHash(kernel_name, query_tensor, key_tensor, cos_tensor, sin_tensor, position_ids_tensor, cos_format_imm);
  auto tiling_key = CalcInternalOpTilingHash(kernel_name, query_tensor, key_tensor, cos_tensor, sin_tensor, position_ids_tensor, cos_format_imm);
  kernel_info_->Call(op, op_key, tiling_key, query_tensor, key_tensor, cos_tensor, sin_tensor, position_ids_tensor, cos_format_imm);
}

void InternalPagedAttentionKernelInfoAdapter::CreateKernelInfo(const std::string &kernel_name) {
  if (kernel_info_ != nullptr) {
    return;
  }
  if (Factory<InternalKernelInfo>::Instance().IsRegistered(kernel_name)) {
    MS_LOG(INFO) << "Supported by Internal Op: " << kernel_name;
    kernel_info_ =
      std::dynamic_pointer_cast<PagedAttention>(Factory<InternalKernelInfo>::Instance().Create(kernel_name));
  }
  if (kernel_info_ == nullptr) {
    MS_LOG(EXCEPTION) << "Internal can't find Op[" << kernel_name << "]";
    return;
  }
}

void InternalPagedAttentionKernelInfoAdapter::InternalKernelCall(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &query_tensor, const mindspore::tensor::TensorPtr &key_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &value_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &block_tables_tensor, const std::optional<mindspore::tensor::TensorPtr> &context_lens_tensor, const std::optional<mindspore::tensor::TensorPtr> &antiquant_scale_tensor, const std::optional<mindspore::tensor::TensorPtr> &antiquant_offset_tensor, const std::optional<mindspore::tensor::TensorPtr> &attn_mask_tensor, const std::optional<mindspore::tensor::TensorPtr> &q_seq_lens_tensor, const std::optional<mindspore::tensor::TensorPtr> &alibi_mask_tensor, const int64_t &head_num_imm, const float &scale_value_imm, const int64_t &kv_head_num_imm, const int64_t &kv_cache_quant_mode_imm, const int64_t &mask_mode_imm, const int64_t &mla_v_dim_imm) {
  auto kernel_name = op->primitive()->name();
  CreateKernelInfo(kernel_name);
  auto op_key = CalcInternalOpApiHash(kernel_name, query_tensor, key_cache_tensor, value_cache_tensor, block_tables_tensor, context_lens_tensor, antiquant_scale_tensor, antiquant_offset_tensor, attn_mask_tensor, q_seq_lens_tensor, alibi_mask_tensor, head_num_imm, scale_value_imm, kv_head_num_imm, kv_cache_quant_mode_imm, mask_mode_imm, mla_v_dim_imm);
  auto tiling_key = CalcInternalOpTilingHash(kernel_name, query_tensor, key_cache_tensor, value_cache_tensor, block_tables_tensor, context_lens_tensor, antiquant_scale_tensor, antiquant_offset_tensor, attn_mask_tensor, q_seq_lens_tensor, alibi_mask_tensor, head_num_imm, scale_value_imm, kv_head_num_imm, kv_cache_quant_mode_imm, mask_mode_imm, mla_v_dim_imm);
  kernel_info_->Call(op, op_key, tiling_key, query_tensor, key_cache_tensor, value_cache_tensor, block_tables_tensor, context_lens_tensor, antiquant_scale_tensor, antiquant_offset_tensor, attn_mask_tensor, q_seq_lens_tensor, alibi_mask_tensor, head_num_imm, scale_value_imm, kv_head_num_imm, kv_cache_quant_mode_imm, mask_mode_imm, mla_v_dim_imm);
}

void InternalFlashAttentionScoreKernelInfoAdapter::CreateKernelInfo(const std::string &kernel_name) {
  if (kernel_info_ != nullptr) {
    return;
  }
  if (Factory<InternalKernelInfo>::Instance().IsRegistered(kernel_name)) {
    MS_LOG(INFO) << "Supported by Internal Op: " << kernel_name;
    kernel_info_ =
      std::dynamic_pointer_cast<FlashAttentionScore>(Factory<InternalKernelInfo>::Instance().Create(kernel_name));
  }
  if (kernel_info_ == nullptr) {
    MS_LOG(EXCEPTION) << "Internal can't find Op[" << kernel_name << "]";
    return;
  }
}

void InternalFlashAttentionScoreKernelInfoAdapter::InternalKernelCall(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &query_tensor, const mindspore::tensor::TensorPtr &key_tensor, const mindspore::tensor::TensorPtr &value_tensor, const std::optional<mindspore::tensor::TensorPtr> &real_shift_tensor, const std::optional<mindspore::tensor::TensorPtr> &drop_mask_tensor, const std::optional<mindspore::tensor::TensorPtr> &padding_mask_tensor, const std::optional<mindspore::tensor::TensorPtr> &attn_mask_tensor, const std::vector<int64_t> &prefix_vector, const std::vector<int64_t> &actual_seq_qlen_vector, const std::vector<int64_t> &actual_seq_kvlen_vector, const int64_t &head_num_imm, const float &keep_prob_imm, const float &scale_value_imm, const int64_t &pre_tokens_imm, const int64_t &next_tokens_imm, const int64_t &inner_precise_imm, const int64_t &input_layout_imm, const int64_t &sparse_mode_imm) {
  auto kernel_name = op->primitive()->name();
  CreateKernelInfo(kernel_name);
  auto op_key = CalcInternalOpApiHash(kernel_name, query_tensor, key_tensor, value_tensor, real_shift_tensor, drop_mask_tensor, padding_mask_tensor, attn_mask_tensor, prefix_vector, actual_seq_qlen_vector, actual_seq_kvlen_vector, head_num_imm, keep_prob_imm, scale_value_imm, pre_tokens_imm, next_tokens_imm, inner_precise_imm, input_layout_imm, sparse_mode_imm);
  auto tiling_key = CalcInternalOpTilingHash(kernel_name, query_tensor, key_tensor, value_tensor, real_shift_tensor, drop_mask_tensor, padding_mask_tensor, attn_mask_tensor, prefix_vector, actual_seq_qlen_vector, actual_seq_kvlen_vector, head_num_imm, keep_prob_imm, scale_value_imm, pre_tokens_imm, next_tokens_imm, inner_precise_imm, input_layout_imm, sparse_mode_imm);
  kernel_info_->Call(op, op_key, tiling_key, query_tensor, key_tensor, value_tensor, real_shift_tensor, drop_mask_tensor, padding_mask_tensor, attn_mask_tensor, prefix_vector, actual_seq_qlen_vector, actual_seq_kvlen_vector, head_num_imm, keep_prob_imm, scale_value_imm, pre_tokens_imm, next_tokens_imm, inner_precise_imm, input_layout_imm, sparse_mode_imm);
}

void InternalReshapeAndCacheKernelInfoAdapter::CreateKernelInfo(const std::string &kernel_name) {
  if (kernel_info_ != nullptr) {
    return;
  }
  if (Factory<InternalKernelInfo>::Instance().IsRegistered(kernel_name)) {
    MS_LOG(INFO) << "Supported by Internal Op: " << kernel_name;
    kernel_info_ =
      std::dynamic_pointer_cast<ReshapeAndCache>(Factory<InternalKernelInfo>::Instance().Create(kernel_name));
  }
  if (kernel_info_ == nullptr) {
    MS_LOG(EXCEPTION) << "Internal can't find Op[" << kernel_name << "]";
    return;
  }
}

void InternalReshapeAndCacheKernelInfoAdapter::InternalKernelCall(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &key_tensor, const std::optional<mindspore::tensor::TensorPtr> &value_tensor, const std::optional<mindspore::tensor::TensorPtr> &key_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &value_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &slot_mapping_tensor) {
  auto kernel_name = op->primitive()->name();
  CreateKernelInfo(kernel_name);
  auto op_key = CalcInternalOpApiHash(kernel_name, key_tensor, value_tensor, key_cache_tensor, value_cache_tensor, slot_mapping_tensor);
  auto tiling_key = CalcInternalOpTilingHash(kernel_name, key_tensor, value_tensor, key_cache_tensor, value_cache_tensor, slot_mapping_tensor);
  kernel_info_->Call(op, op_key, tiling_key, key_tensor, value_tensor, key_cache_tensor, value_cache_tensor, slot_mapping_tensor);
}
MS_KERNEL_INFO_ADAPTER_REG(ApplyRotaryPosEmb, InternalApplyRotaryPosEmbKernelInfoAdapter, ApplyRotaryPosEmbKernelInfoAdapter);
MS_KERNEL_INFO_ADAPTER_REG(PagedAttention, InternalPagedAttentionKernelInfoAdapter, PagedAttentionKernelInfoAdapter);
MS_KERNEL_INFO_ADAPTER_REG(FlashAttentionScore, InternalFlashAttentionScoreKernelInfoAdapter, FlashAttentionScoreKernelInfoAdapter);
MS_KERNEL_INFO_ADAPTER_REG(ReshapeAndCache, InternalReshapeAndCacheKernelInfoAdapter, ReshapeAndCacheKernelInfoAdapter);
}  // namespace kernel
}  // namespace mindspore

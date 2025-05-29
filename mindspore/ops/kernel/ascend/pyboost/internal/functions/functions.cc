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
#include "kernel/ascend/pyboost/internal/functions/functions.h"

#include <string>
#include <utility>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>

#include "runtime/hardware/device_context_manager.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"

namespace mindspore {
namespace kernel {
static bool is_plugin_loaded = false;
void LoadPlugin() {
  // tryp load so file
  std::string cur_so_path;
  auto ret = plugin_loader::PluginLoader::GetPluginPath(&cur_so_path);
  MS_LOG(INFO) << "get so path " << cur_so_path << " return " << ret;
  auto targe_so_path = cur_so_path + "/ascend/" + "libmindspore_internal_kernels.so";

  std::stringstream dlopen_error_msg;
  std::map<std::string, void *> plugin_maps;
  ret = plugin_loader::PluginLoader::LoadDynamicLib(targe_so_path, &plugin_maps, &dlopen_error_msg);
  if (!ret) {
    MS_LOG(ERROR) << "load so failed " << dlopen_error_msg.str();
  }
  is_plugin_loaded = true;
}

void internal_apply_rotary_pos_emb(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &query_tensor, const mindspore::tensor::TensorPtr &key_tensor, const mindspore::tensor::TensorPtr &cos_tensor, const mindspore::tensor::TensorPtr &sin_tensor, const mindspore::tensor::TensorPtr &position_ids_tensor, const int64_t &cos_format_imm) {
  if (!is_plugin_loaded) {
    LoadPlugin();
  }
  static std::shared_ptr<ApplyRotaryPosEmbKernelInfoAdapter> kernel_info_adapter = nullptr;
  if (kernel_info_adapter == nullptr) {
    kernel_info_adapter = Factory<ApplyRotaryPosEmbKernelInfoAdapter>::Instance().Create("ApplyRotaryPosEmb");
  }
  std::shared_ptr<ApplyRotaryPosEmbKernelInfoAdapter> kernel_info_adapter_ptr = kernel_info_adapter;
  pyboost::PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, kernel_info_adapter_ptr, query_tensor, key_tensor, cos_tensor, sin_tensor, position_ids_tensor, cos_format_imm]() {
      kernel_info_adapter_ptr->InternalKernelCall(op, query_tensor, key_tensor, cos_tensor, sin_tensor, position_ids_tensor, cos_format_imm);
    }
  ));
}

void internal_paged_attention(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &query_tensor, const mindspore::tensor::TensorPtr &key_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &value_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &block_tables_tensor, const std::optional<mindspore::tensor::TensorPtr> &context_lens_tensor, const std::optional<mindspore::tensor::TensorPtr> &antiquant_scale_tensor, const std::optional<mindspore::tensor::TensorPtr> &antiquant_offset_tensor, const std::optional<mindspore::tensor::TensorPtr> &attn_mask_tensor, const std::optional<mindspore::tensor::TensorPtr> &q_seq_lens_tensor, const std::optional<mindspore::tensor::TensorPtr> &alibi_mask_tensor, const int64_t &head_num_imm, const float &scale_value_imm, const int64_t &kv_head_num_imm, const int64_t &kv_cache_quant_mode_imm, const int64_t &mask_mode_imm, const int64_t &mla_v_dim_imm) {
  if (!is_plugin_loaded) {
    LoadPlugin();
  }
  static std::shared_ptr<PagedAttentionKernelInfoAdapter> kernel_info_adapter = nullptr;
  if (kernel_info_adapter == nullptr) {
    kernel_info_adapter = Factory<PagedAttentionKernelInfoAdapter>::Instance().Create("PagedAttention");
  }
  std::shared_ptr<PagedAttentionKernelInfoAdapter> kernel_info_adapter_ptr = kernel_info_adapter;
  pyboost::PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, kernel_info_adapter_ptr, query_tensor, key_cache_tensor, value_cache_tensor, block_tables_tensor, context_lens_tensor, antiquant_scale_tensor, antiquant_offset_tensor, attn_mask_tensor, q_seq_lens_tensor, alibi_mask_tensor, head_num_imm, scale_value_imm, kv_head_num_imm, kv_cache_quant_mode_imm, mask_mode_imm, mla_v_dim_imm]() {
      kernel_info_adapter_ptr->InternalKernelCall(op, query_tensor, key_cache_tensor, value_cache_tensor, block_tables_tensor, context_lens_tensor, antiquant_scale_tensor, antiquant_offset_tensor, attn_mask_tensor, q_seq_lens_tensor, alibi_mask_tensor, head_num_imm, scale_value_imm, kv_head_num_imm, kv_cache_quant_mode_imm, mask_mode_imm, mla_v_dim_imm);
    }
  ));
}

void internal_reshape_and_cache(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &key_tensor, const std::optional<mindspore::tensor::TensorPtr> &value_tensor, const std::optional<mindspore::tensor::TensorPtr> &key_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &value_cache_tensor, const std::optional<mindspore::tensor::TensorPtr> &slot_mapping_tensor) {
  if (!is_plugin_loaded) {
    LoadPlugin();
  }
  static std::shared_ptr<ReshapeAndCacheKernelInfoAdapter> kernel_info_adapter = nullptr;
  if (kernel_info_adapter == nullptr) {
    kernel_info_adapter = Factory<ReshapeAndCacheKernelInfoAdapter>::Instance().Create("ReshapeAndCache");
  }
  std::shared_ptr<ReshapeAndCacheKernelInfoAdapter> kernel_info_adapter_ptr = kernel_info_adapter;
  pyboost::PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, kernel_info_adapter_ptr, key_tensor, value_tensor, key_cache_tensor, value_cache_tensor, slot_mapping_tensor]() {
      kernel_info_adapter_ptr->InternalKernelCall(op, key_tensor, value_tensor, key_cache_tensor, value_cache_tensor, slot_mapping_tensor);
    }
  ));
}

void internal_flash_attention_score(const std::shared_ptr<pyboost::OpRunner> &op, const mindspore::tensor::TensorPtr &query_tensor, const mindspore::tensor::TensorPtr &key_tensor, const mindspore::tensor::TensorPtr &value_tensor, const std::optional<mindspore::tensor::TensorPtr> &real_shift_tensor, const std::optional<mindspore::tensor::TensorPtr> &drop_mask_tensor, const std::optional<mindspore::tensor::TensorPtr> &padding_mask_tensor, const std::optional<mindspore::tensor::TensorPtr> &attn_mask_tensor, const std::vector<int64_t> &prefix_vector, const std::vector<int64_t> &actual_seq_qlen_vector, const std::vector<int64_t> &actual_seq_kvlen_vector, const int64_t &head_num_imm, const float &keep_prob_imm, const float &scale_value_imm, const int64_t &pre_tokens_imm, const int64_t &next_tokens_imm, const int64_t &inner_precise_imm, const int64_t &input_layout_imm, const int64_t &sparse_mode_imm) {
  if (!is_plugin_loaded) {
    LoadPlugin();
  }
  static std::shared_ptr<FlashAttentionScoreKernelInfoAdapter> kernel_info_adapter = nullptr;
  if (kernel_info_adapter == nullptr) {
    kernel_info_adapter = Factory<FlashAttentionScoreKernelInfoAdapter>::Instance().Create("FlashAttentionScore");
  }
  std::shared_ptr<FlashAttentionScoreKernelInfoAdapter> kernel_info_adapter_ptr = kernel_info_adapter;
  pyboost::PyBoostUtils::DispatchRun(
  std::make_shared<runtime::PyBoostDeviceTask>(
    [op, kernel_info_adapter_ptr, query_tensor, key_tensor, value_tensor, real_shift_tensor, drop_mask_tensor, padding_mask_tensor, attn_mask_tensor, prefix_vector, actual_seq_qlen_vector, actual_seq_kvlen_vector, head_num_imm, keep_prob_imm, scale_value_imm, pre_tokens_imm, next_tokens_imm, inner_precise_imm, input_layout_imm, sparse_mode_imm]() {
      kernel_info_adapter_ptr->InternalKernelCall(op, query_tensor, key_tensor, value_tensor, real_shift_tensor, drop_mask_tensor, padding_mask_tensor, attn_mask_tensor, prefix_vector, actual_seq_qlen_vector, actual_seq_kvlen_vector, head_num_imm, keep_prob_imm, scale_value_imm, pre_tokens_imm, next_tokens_imm, inner_precise_imm, input_layout_imm, sparse_mode_imm);
    }
  ));
}
}  // namespace kernel
}  // namespace mindspore

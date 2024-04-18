/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/kernel/opapi/aclnn/fused_infer_attention_score_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
using mindspore::transform::FASInputLayoutMode;
namespace kernel {
constexpr size_t kFIASInputMinNum = 28;
enum FusedInferAttentionScoreFixedInputsInverseIndex : size_t {
  kFIASInputSoftmaxLseFlagInverseIndex = 1,  // last input
  kFIASInputAntiquantModeInverseIndex,
  kFIASInputBlockSizeInverseIndex,
  kFIASInputInnerPreciseInverseIndex,
  kFIASInputSparseModeInverseIndex,
  kFIASInputNumKeyValueHeadsInverseIndex,
  kFIASInputLayoutInverseIndex,
  kFIASInputNextTokensInverseIndex,
  kFIASInputPreTokensInverseIndex,
  kFIASInputScaleInverseIndex,
  kFIASInputNumHeadsInverseIndex,
  kFIASInputKvPaddingSizeInverseIndex,
  kFIASInputQueryPaddingSizeInverseIndex,
  kFIASInputBlockTableInverseIndex,
  kFIASInputAntiquantOffsetInverseIndex,
  kFIASInputAntiquantScaleInverseIndex,
  kFIASInputQuantOffset2InverseIndex,
  kFIASInputQuantScale2InverseIndex,
  kFIASInputDequantScale2InverseIndex,
  kFIASInputQuantScale1InverseIndex,
  kFIASInputDequantScale1InverseIndex,
  kFIASInputActualSeqLengthsKvInverseIndex,
  kFIASInputActualSeqLengthsInverseIndex,
  kFIASInputAttnMaskInverseIndex,
  kFIASInputPseShiftInverseIndex,
  kFIASInputsFixedInputsNum,
};

void FusedInferAttentionScoreAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                      const std::vector<KernelTensor *> &outputs) {
  auto actual_seq_lengths = inputs[inputs.size() - kFIASInputActualSeqLengthsInverseIndex];
  MS_EXCEPTION_IF_NULL(actual_seq_lengths);
  std::vector<int64_t> actual_seq_lengths_array;
  if (actual_seq_lengths->type_id() != kMetaTypeNone) {
    actual_seq_lengths_array = actual_seq_lengths->GetValueWithCheck<std::vector<int64_t>>();
  }
  auto actual_seq_lengths_kv = inputs[inputs.size() - kFIASInputActualSeqLengthsKvInverseIndex];
  MS_EXCEPTION_IF_NULL(actual_seq_lengths_kv);
  std::vector<int64_t> actual_seq_lengths_kv_array;
  if (actual_seq_lengths_kv->type_id() != kMetaTypeNone) {
    actual_seq_lengths_kv_array = actual_seq_lengths_kv->GetValueWithCheck<std::vector<int64_t>>();
  }
  auto num_heads = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputNumHeadsInverseIndex]);
  auto scale = transform::ConvertKernelTensor<float>(inputs[inputs.size() - kFIASInputScaleInverseIndex]);
  auto pre_tokens = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputPreTokensInverseIndex]);
  auto next_tokens = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputNextTokensInverseIndex]);
  auto input_layout_value =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputLayoutInverseIndex]);
  auto input_layout_string = FASInputLayoutMode::ConvertEnumToString(input_layout_value);
  auto num_key_value_heads =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputNumKeyValueHeadsInverseIndex]);
  auto sparse_mode = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputSparseModeInverseIndex]);
  auto inner_precise =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputInnerPreciseInverseIndex]);
  auto block_size = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputBlockSizeInverseIndex]);
  auto antiquant_mode =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputAntiquantModeInverseIndex]);
  auto softmax_lse_flag =
    transform::ConvertKernelTensor<bool>(inputs[inputs.size() - kFIASInputSoftmaxLseFlagInverseIndex]);
  // dynamic inputs
  auto dyn_input_num = (inputs.size() - kFIASInputsFixedInputsNum) / 2;
  auto key_index_begin = 1;
  auto value_index_begin = key_index_begin + dyn_input_num;
  std::vector<KernelTensor *> key_tensors(inputs.begin() + key_index_begin,
                                          inputs.begin() + key_index_begin + dyn_input_num - 1);
  std::vector<KernelTensor *> value_tensors(inputs.begin() + value_index_begin,
                                            inputs.begin() + value_index_begin + dyn_input_num - 1);
  if (inputs.size() == kFIASInputMinNum) {
    key_tensors.clear();
    value_tensors.clear();
    key_tensors = transform::ConvertKernelTensor<std::vector<KernelTensor *>>(inputs[kIndex1]);
    value_tensors = transform::ConvertKernelTensor<std::vector<KernelTensor *>>(inputs[kIndex2]);
  }

  GetWorkspaceForResize(inputs[kIndex0], key_tensors, value_tensors,
                        inputs[inputs.size() - kFIASInputPseShiftInverseIndex],
                        inputs[inputs.size() - kFIASInputAttnMaskInverseIndex], actual_seq_lengths_array,
                        actual_seq_lengths_kv_array, inputs[inputs.size() - kFIASInputDequantScale1InverseIndex],
                        inputs[inputs.size() - kFIASInputQuantScale1InverseIndex],
                        inputs[inputs.size() - kFIASInputDequantScale2InverseIndex],
                        inputs[inputs.size() - kFIASInputQuantScale2InverseIndex],
                        inputs[inputs.size() - kFIASInputQuantOffset2InverseIndex],
                        inputs[inputs.size() - kFIASInputAntiquantScaleInverseIndex],
                        inputs[inputs.size() - kFIASInputAntiquantOffsetInverseIndex],
                        inputs[inputs.size() - kFIASInputBlockTableInverseIndex],
                        inputs[inputs.size() - kFIASInputQueryPaddingSizeInverseIndex],
                        inputs[inputs.size() - kFIASInputKvPaddingSizeInverseIndex], num_heads, scale, pre_tokens,
                        next_tokens, input_layout_string, num_key_value_heads, sparse_mode, inner_precise, block_size,
                        antiquant_mode, softmax_lse_flag, outputs[kIndex0], outputs[kIndex1]);
}

bool FusedInferAttentionScoreAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                            const std::vector<KernelTensor *> &workspace,
                                            const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto actual_seq_lengths = inputs[inputs.size() - kFIASInputActualSeqLengthsInverseIndex];
  MS_EXCEPTION_IF_NULL(actual_seq_lengths);
  std::vector<int64_t> actual_seq_lengths_array;
  if (actual_seq_lengths->type_id() != kMetaTypeNone) {
    actual_seq_lengths_array = actual_seq_lengths->GetValueWithCheck<std::vector<int64_t>>();
  }
  auto actual_seq_lengths_kv = inputs[inputs.size() - kFIASInputActualSeqLengthsKvInverseIndex];
  MS_EXCEPTION_IF_NULL(actual_seq_lengths_kv);
  std::vector<int64_t> actual_seq_lengths_kv_array;
  if (actual_seq_lengths_kv->type_id() != kMetaTypeNone) {
    actual_seq_lengths_kv_array = actual_seq_lengths_kv->GetValueWithCheck<std::vector<int64_t>>();
  }
  auto num_heads = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputNumHeadsInverseIndex]);
  auto scale = transform::ConvertKernelTensor<float>(inputs[inputs.size() - kFIASInputScaleInverseIndex]);
  auto pre_tokens = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputPreTokensInverseIndex]);
  auto next_tokens = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputNextTokensInverseIndex]);
  auto input_layout_value =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputLayoutInverseIndex]);
  auto input_layout_string = FASInputLayoutMode::ConvertEnumToString(input_layout_value);
  auto num_key_value_heads =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputNumKeyValueHeadsInverseIndex]);
  auto sparse_mode = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputSparseModeInverseIndex]);
  auto inner_precise =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputInnerPreciseInverseIndex]);
  auto block_size = transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputBlockSizeInverseIndex]);
  auto antiquant_mode =
    transform::ConvertKernelTensor<int64_t>(inputs[inputs.size() - kFIASInputAntiquantModeInverseIndex]);
  auto softmax_lse_flag =
    transform::ConvertKernelTensor<bool>(inputs[inputs.size() - kFIASInputSoftmaxLseFlagInverseIndex]);
  // dynamic inputs
  auto dyn_input_num = (inputs.size() - kFIASInputsFixedInputsNum) / 2;
  auto key_index_begin = 1;
  auto value_index_begin = key_index_begin + dyn_input_num;
  std::vector<KernelTensor *> key_tensors(inputs.begin() + key_index_begin,
                                          inputs.begin() + key_index_begin + dyn_input_num - 1);
  std::vector<KernelTensor *> value_tensors(inputs.begin() + value_index_begin,
                                            inputs.begin() + value_index_begin + dyn_input_num - 1);
  if (inputs.size() == kFIASInputMinNum) {
    key_tensors.clear();
    value_tensors.clear();
    key_tensors = transform::ConvertKernelTensor<std::vector<KernelTensor *>>(inputs[kIndex1]);
    value_tensors = transform::ConvertKernelTensor<std::vector<KernelTensor *>>(inputs[kIndex2]);
  }

  ParseGenExecutor(GEN_EXECUTOR_BOOST(
    op_type_, hash_id_, inputs[kIndex0], key_tensors, value_tensors,
    inputs[inputs.size() - kFIASInputPseShiftInverseIndex], inputs[inputs.size() - kFIASInputAttnMaskInverseIndex],
    actual_seq_lengths_array, actual_seq_lengths_kv_array, inputs[inputs.size() - kFIASInputDequantScale1InverseIndex],
    inputs[inputs.size() - kFIASInputQuantScale1InverseIndex],
    inputs[inputs.size() - kFIASInputDequantScale2InverseIndex],
    inputs[inputs.size() - kFIASInputQuantScale2InverseIndex],
    inputs[inputs.size() - kFIASInputQuantOffset2InverseIndex],
    inputs[inputs.size() - kFIASInputAntiquantScaleInverseIndex],
    inputs[inputs.size() - kFIASInputAntiquantOffsetInverseIndex],
    inputs[inputs.size() - kFIASInputBlockTableInverseIndex],
    inputs[inputs.size() - kFIASInputQueryPaddingSizeInverseIndex],
    inputs[inputs.size() - kFIASInputKvPaddingSizeInverseIndex], num_heads, scale, pre_tokens, next_tokens,
    input_layout_string, num_key_value_heads, sparse_mode, inner_precise, block_size, antiquant_mode, softmax_lse_flag,
    outputs[kIndex0], outputs[kIndex1]));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(FusedInferAttentionScore, FusedInferAttentionScoreAscend);
}  // namespace kernel
}  // namespace mindspore

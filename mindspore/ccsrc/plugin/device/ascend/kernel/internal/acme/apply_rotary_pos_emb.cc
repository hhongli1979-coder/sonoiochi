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

#include "plugin/device/ascend/kernel/internal/acme/apply_rotary_pos_emb.h"

#include <memory>
#include "kernel/kernel.h"
#include "utils/llm_manager.h"
#include "utils/ms_context.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_utils.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_in_out_map.h"

namespace mindspore {
namespace kernel {
bool AcmeApplyRotaryPosEmb::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  soc_ = ms_context->ascend_soc_version();
  if (soc_ == "ascend310p") {
    auto &llm_manager = LLMManager::GetInstance();
    llm_manager.add_force_resize_kernel(kernel_name_);
    MS_LOG(INFO) << "Force op '" << kernel_name_ << "' to be resized to update op param 'seq_len'";
  }
  return AcmeKernelMod::Init(inputs, outputs);
}

acme::AcmeOpPtr AcmeApplyRotaryPosEmb::CreateKernel(const acme::InputsImmutableInfoList &inputs_ii,
                                                    const acme::OutputsImmutableInfoList &outputs_ii,
                                                    const std::vector<KernelTensor *> &ms_inputs,
                                                    const std::vector<KernelTensor *> &ms_outputs) {
  acme::ApplyRotaryPosEmbParam param;
  auto last_input = ms_inputs.at(kIndex5);
  if (last_input->dtype_id() == TypeId::kNumberTypeInt64) {
    param.cos_format = static_cast<int32_t>(last_input->GetValue<int64_t>().value());
  } else {
    MS_LOG(EXCEPTION) << "ApplyRotaryPosEmb input[5] dtype is not kNumberTypeInt64";
  }

  if (soc_ == "ascend310p") {
    GetSeqLenFromGraphInput(kernel_name_, "batch_valid_length", &batch_valid_length_);
    param.batch_valid_length = batch_valid_length_;
  }
  return acme::CreateApplyRotaryPosEmbOp(inputs_ii, outputs_ii, param, acme::kAcmeApplyRotaryPosEmbOpName);
}
uint64_t AcmeApplyRotaryPosEmb::GenerateTilingKey(const std::vector<KernelTensor *> &inputs) {
  // User defined CacheKey, the inputs should include all the factors which will affect tiling result.
  return AcmeTilingCache::GenerateKey(kernel_name_, inputs, batch_valid_length_);
}

MS_ACME_KERNEL_FACTORY_REG(ApplyRotaryPosEmb, acme::kAcmeApplyRotaryPosEmbOpName, AcmeApplyRotaryPosEmb);
REG_MS_TO_INTERNAL_IN_TENSOR_IDX_MAP(ApplyRotaryPosEmb, INPUT_NUM_5, INDEX_0, INDEX_1, INDEX_2, INDEX_3, INDEX_4);
REG_MS_TO_INTERNAL_OUT_TENSOR_IDX_MAP(ApplyRotaryPosEmb, OUTPUT_NUM_2, INDEX_0, INDEX_1);
}  // namespace kernel
}  // namespace mindspore

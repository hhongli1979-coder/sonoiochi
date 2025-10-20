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

#include "kernel/ascend/aclnn/kernel_mod_impl/customize/nsa_selected_attention_infer_aclnn_kernel.h"
#include <vector>
#include <string>
#include "ir/tensor.h"
#include "kernel/ascend/acl_ir/acl_helper.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
void NsaSelectedAttentionInferAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                               const std::vector<KernelTensor *> &outputs) {
  MS_EXCEPTION_IF_NULL(primitive_);
  auto layout =
    device::ascend::ConvertKernelTensor<int64_t>(inputs[kNsaSelectedAttentionInferInputLayoutOptionalIndex]);
  layout_str_ = device::ascend::FASInputLayoutMode::ConvertEnumToString(layout);
  GetWorkspaceForResize(
    inputs[kNsaSelectedAttentionInferQueryIndex], inputs[kNsaSelectedAttentionInferKeyIndex],
    inputs[kNsaSelectedAttentionInferValueIndex], inputs[kNsaSelectedAttentionInferTopkIndicesIndex],
    inputs[kNsaSelectedAttentionInferAttenMaskIndex], inputs[kNsaSelectedAttentionInferBlockTableOptionalIndex],
    inputs[kNsaSelectedAttentionInferActualQSeqLenOptionalIndex],
    inputs[kNsaSelectedAttentionInferActualSelKvSeqLenOptionalIndex], layout_str_,
    inputs[kNsaSelectedAttentionInferNumHeadsIndex], inputs[kNsaSelectedAttentionInferNumKeyValueHeadsIndex],
    inputs[kNsaSelectedAttentionInferSelectBlockSizeIndex], inputs[kNsaSelectedAttentionInferSelectBlockCountIndex],
    inputs[kNsaSelectedAttentionInferPageBlockSizeIndex], inputs[kNsaSelectedAttentionInferScaleValueIndex],
    inputs[kNsaSelectedAttentionInferSparseModeIndex], outputs[kNsaSelectedAttentionInferOutput]);
  return;
}

bool NsaSelectedAttentionInferAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                                     const std::vector<KernelTensor *> &workspace,
                                                     const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  RunOp(stream_ptr, workspace, inputs[kNsaSelectedAttentionInferQueryIndex], inputs[kNsaSelectedAttentionInferKeyIndex],
        inputs[kNsaSelectedAttentionInferValueIndex], inputs[kNsaSelectedAttentionInferTopkIndicesIndex],
        inputs[kNsaSelectedAttentionInferAttenMaskIndex], inputs[kNsaSelectedAttentionInferBlockTableOptionalIndex],
        inputs[kNsaSelectedAttentionInferActualQSeqLenOptionalIndex],
        inputs[kNsaSelectedAttentionInferActualSelKvSeqLenOptionalIndex], layout_str_,
        inputs[kNsaSelectedAttentionInferNumHeadsIndex], inputs[kNsaSelectedAttentionInferNumKeyValueHeadsIndex],
        inputs[kNsaSelectedAttentionInferSelectBlockSizeIndex], inputs[kNsaSelectedAttentionInferSelectBlockCountIndex],
        inputs[kNsaSelectedAttentionInferPageBlockSizeIndex], inputs[kNsaSelectedAttentionInferScaleValueIndex],
        inputs[kNsaSelectedAttentionInferSparseModeIndex], outputs[kNsaSelectedAttentionInferOutput]);
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(NsaSelectedAttentionInfer, NsaSelectedAttentionInferAclnnKernelMod);
}  // namespace kernel
}  // namespace mindspore

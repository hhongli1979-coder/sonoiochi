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
#ifndef MINDSPORE_OPS_KERNEL_ASCEND_OPAPI_ACLNN_NSA_SELECTED_ATTENTION_INFER_ACLNN_KERNEL_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_OPAPI_ACLNN_NSA_SELECTED_ATTENTION_INFER_ACLNN_KERNEL_H_
#include <vector>
#include <utility>
#include <string>
#include "ops/base_operator.h"
#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h"
#include "kernel/ascend/acl_ir/acl_convert.h"

namespace mindspore {
namespace kernel {
class NsaSelectedAttentionInferAclnnKernelMod : public AclnnKernelMod {
 public:
  NsaSelectedAttentionInferAclnnKernelMod() : AclnnKernelMod(std::move("aclnnNsaSelectedAttentionInfer")) {}
  ~NsaSelectedAttentionInferAclnnKernelMod() = default;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE()
  enum NsaSelectedAttentionInferInputIndex : size_t {
    kNsaSelectedAttentionInferQueryIndex = 0,
    kNsaSelectedAttentionInferKeyIndex = 1,
    kNsaSelectedAttentionInferValueIndex = 2,
    kNsaSelectedAttentionInferTopkIndicesIndex = 3,
    kNsaSelectedAttentionInferAttenMaskIndex = 4,
    kNsaSelectedAttentionInferBlockTableOptionalIndex = 5,
    kNsaSelectedAttentionInferActualQSeqLenOptionalIndex = 6,
    kNsaSelectedAttentionInferActualSelKvSeqLenOptionalIndex = 7,
    kNsaSelectedAttentionInferInputLayoutOptionalIndex = 8,
    kNsaSelectedAttentionInferNumHeadsIndex = 9,
    kNsaSelectedAttentionInferNumKeyValueHeadsIndex = 10,
    kNsaSelectedAttentionInferSelectBlockSizeIndex = 11,
    kNsaSelectedAttentionInferSelectBlockCountIndex = 12,
    kNsaSelectedAttentionInferPageBlockSizeIndex = 13,
    kNsaSelectedAttentionInferScaleValueIndex = 14,
    kNsaSelectedAttentionInferSparseModeIndex = 15,
    kNsaSelectedAttentionInferInputsNum = 16
  };
  enum NsaSelectedAttentionInferOutputIndex : size_t {
    kNsaSelectedAttentionInferOutput = 0,
    kNsaSelectedAttentionInferOutputsNum = 1
  };
  std::string layout_str_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_OPAPI_ACLNN_NSA_SELECTED_ATTENTION_INFER_ACLNN_KERNEL_H_

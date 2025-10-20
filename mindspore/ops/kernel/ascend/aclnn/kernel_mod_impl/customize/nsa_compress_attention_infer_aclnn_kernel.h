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
#ifndef MINDSPORE_OPS_KERNEL_ASCEND_OPAPI_ACLNN_NSA_COMPRESS_ATTENTION_INFER_ACLNN_KERNEL_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_OPAPI_ACLNN_NSA_COMPRESS_ATTENTION_INFER_ACLNN_KERNEL_H_
#include <vector>
#include <utility>
#include <string>
#include "ops/base_operator.h"
#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h"
#include "kernel/ascend/acl_ir/acl_convert.h"

namespace mindspore {
namespace kernel {
class NsaCompressAttentionInferAclnnKernelMod : public AclnnKernelMod {
 public:
  NsaCompressAttentionInferAclnnKernelMod() : AclnnKernelMod(std::move("aclnnNsaCompressAttentionInfer")) {}
  ~NsaCompressAttentionInferAclnnKernelMod() = default;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;

 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE()
  enum NsaCompressAttentionInferInputIndex : size_t {
    kNsaCompressAttentionInferQueryIndex = 0,
    kNsaCompressAttentionInferKeyIndex = 1,
    kNsaCompressAttentionInferValueIndex = 2,
    kNsaCompressAttentionInferAttentionMaskOptionalIndex = 3,
    kNsaCompressAttentionInferBlockTableOptionalIndex = 4,
    kNsaCompressAttentionInferActualQSeqLenOptionalIndex = 5,
    kNsaCompressAttentionInferActualCmpKvSeqLenOptionalIndex = 6,
    kNsaCompressAttentionInferActualSelKvSeqLenOptionalIndex = 7,
    kNsaCompressAttentionInferTopKMaskOptionalIndex = 8,
    kNsaCompressAttentionInferNumHeadsIndex = 9,
    kNsaCompressAttentionInferNumKeyValueHeadsIndex = 10,
    kNsaCompressAttentionInferSelectBlockSizeIndex = 11,
    kNsaCompressAttentionInferSelectBlockCountIndex = 12,
    kNsaCompressAttentionInferCompressBlockSizeIndex = 13,
    kNsaCompressAttentionInferCompressBlockStrideIndex = 14,
    kNsaCompressAttentionInferScaleValueIndex = 15,
    kNsaCompressAttentionInferLayoutOptionalIndex = 16,
    kNsaCompressAttentionInferPageBlockSizeIndex = 17,
    kNsaCompressAttentionInferSparseModeIndex = 18,
    kNsaCompressAttentionInferInputsNum = 19
  };
  enum NsaCompressAttentionInferOutputIndex : size_t {
    kNsaCompressAttentionInferOutput = 0,
    kNsaCompressAttentionInferTopKOutput = 1,
    kNsaCompressAttentionInferOutputsNum = 2
  };
  std::string layout_str_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_OPAPI_ACLNN_NSA_COMPRESS_ATTENTION_INFER_ACLNN_KERNEL_H_

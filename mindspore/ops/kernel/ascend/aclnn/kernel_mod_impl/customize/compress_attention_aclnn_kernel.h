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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_COMPRESS_ATTENTION_ACLNN_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_COMPRESS_ATTENTION_ACLNN_KERNEL_MOD_H_

#include <vector>
#include <string>
#include <memory>
#include "ops/base_operator.h"
#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h"
#include "kernel/ascend/acl_ir/acl_convert.h"
#include "plugin/ascend/res_manager/op_adapter/op_adapter_base.h"

namespace mindspore {
using mindspore::device::ascend::FASInputLayoutMode;
namespace kernel {
namespace compress_attention {
using TensorParams = device::ascend::TensorParams;

class CompressAttentionAscend : public AclnnKernelMod {
 public:
  CompressAttentionAscend() : AclnnKernelMod("aclnnCompressAttention") {}
  ~CompressAttentionAscend() = default;

  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) override;
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override;
  bool Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
    MS_EXCEPTION_IF_NULL(outputs[kIndex0]);
    if (outputs[kIndex0]->type_id() != kObjectTypeTensorType) {
      MS_LOG(EXCEPTION) << "now only support tensor type for CompressAttentionKernelTensor in " << op_type_;
    }
    return true;
  }

 private:
  void SetInputs(const std::vector<KernelTensor *> &inputs);
  void SetOutputs(const std::vector<KernelTensor *> &outputs);
  void SetWorkspace(const std::vector<KernelTensor *> &workspace);
  void SetAttr();

  TensorParams query_;
  TensorParams key_;
  TensorParams value_;
  TensorParams compressed_query_;
  TensorParams compressed_key_;
  TensorParams compressed_value_;
  
  float scale_factor_;
  float compress_ratio_;
  int64_t head_num_;
  int64_t seq_len_;
  int64_t hidden_size_;
};

}  // namespace compress_attention
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_COMPRESS_ATTENTION_ACLNN_KERNEL_MOD_H_

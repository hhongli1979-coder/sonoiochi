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

#include "compress_attention_aclnn_kernel.h"
#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_utils.h"
#include "plugin/ascend/res_manager/op_adapter/op_adapter_base.h"
#include "aclnn/aclnn_base.h"

namespace mindspore {
namespace kernel {
namespace compress_attention {

void CompressAttentionAscend::SetInputs(const std::vector<KernelTensor *> &inputs) {
  query_ = device::ascend::TensorParams(inputs[kIndex0]);
  key_ = device::ascend::TensorParams(inputs[kIndex1]);
  value_ = device::ascend::TensorParams(inputs[kIndex2]);
}

void CompressAttentionAscend::SetOutputs(const std::vector<KernelTensor *> &outputs) {
  compressed_query_ = device::ascend::TensorParams(outputs[kIndex0]);
  compressed_key_ = device::ascend::TensorParams(outputs[kIndex1]);
  compressed_value_ = device::ascend::TensorParams(outputs[kIndex2]);
}

void CompressAttentionAscend::SetWorkspace(const std::vector<KernelTensor *> &workspace) {
  // 设置工作空间参数
}

void CompressAttentionAscend::SetAttr() {
  scale_factor_ = GetValue<float>(primitive_->GetAttr("scale_factor"));
  compress_ratio_ = GetValue<float>(primitive_->GetAttr("compress_ratio"));
  head_num_ = GetValue<int64_t>(primitive_->GetAttr("head_num"));
  seq_len_ = GetValue<int64_t>(primitive_->GetAttr("seq_len"));
  hidden_size_ = GetValue<int64_t>(primitive_->GetAttr("hidden_size"));
}

void CompressAttentionAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                               const std::vector<KernelTensor *> &outputs) {
  // 计算工作空间大小
  workspace_size_list_.clear();
  workspace_size_list_.push_back(1024 * 1024);  // 1MB工作空间
}

bool CompressAttentionAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &workspace,
                                     const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  SetInputs(inputs);
  SetOutputs(outputs);
  SetWorkspace(workspace);
  SetAttr();

  // 调用ACLNN算子
  auto ret = aclnnCompressAttention(
      compressed_query_.device_ptr, compressed_query_.device_size, compressed_query_.dtype,
      compressed_key_.device_ptr, compressed_key_.device_size, compressed_key_.dtype,
      compressed_value_.device_ptr, compressed_value_.device_size, compressed_value_.dtype,
      query_.device_ptr, query_.device_size, query_.dtype,
      key_.device_ptr, key_.device_size, key_.dtype,
      value_.device_ptr, value_.device_size, value_.dtype,
      scale_factor_, compress_ratio_, head_num_, seq_len_, hidden_size_,
      stream_ptr);

  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "aclnnCompressAttention failed, ret: " << ret;
    return false;
  }

  return true;
}

}  // namespace compress_attention
}  // namespace kernel
}  // namespace mindspore

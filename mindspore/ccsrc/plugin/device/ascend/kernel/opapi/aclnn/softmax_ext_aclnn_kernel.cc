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
#include "plugin/device/ascend/kernel/opapi/aclnn/softmax_ext_aclnn_kernel.h"

#include <algorithm>
#include <numeric>
#include <vector>
#include <map>
#include <memory>
#include <functional>

#include "abstract/utils.h"
#include "include/common/utils/utils.h"
#include "kernel/kernel.h"
#include "ops/op_utils.h"
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {
void SoftmaxExtAscend::SetWorkspaceForCast(const KernelTensor *input, const KernelTensor *output) {
  const auto &target_type = output->dtype_id();
  cast_hash_id_ = transform::CalcOpApiHash(cast_name_, input, target_type, output);
  if (cache_hash_.count(cast_hash_id_) == 0) {
    const bool use_huge_pages = false;
    auto return_value = GEN_EXECUTOR_CUST(cast_name_, use_huge_pages, input, target_type, output);
    UpdateCastWorkspace(std::get<kWsSizeIndex>(return_value), false);
  } else {
    auto return_value = GEN_EXECUTOR_BOOST(cast_name_, cast_hash_id_, input, target_type, output);
    UpdateCastWorkspace(std::get<kWsSizeIndex>(return_value), true, std::get<kHashIdIndex>(return_value));
  }
}

void SoftmaxExtAscend::UpdateCastWorkspace(uint64_t ws_size, bool boost, uint64_t new_hash_id) {
  cast_ws_size_ = ws_size;
  if (ws_size != 0) {
    workspace_size_list_.emplace_back(ws_size);
  }

  if (boost) {
    cast_hash_id_ = new_hash_id;
  }
}

void SoftmaxExtAscend::ApplyOutputWorkspaceForCast(const KernelTensor *output) {
  const auto &out_shape = output->GetShapeVector();
  auto num = std::accumulate(out_shape.begin(), out_shape.end(), int64_t(1), std::multiplies<int64_t>());
  auto out_size = abstract::TypeIdSize(output->dtype_id()) * num;
  workspace_size_list_.emplace_back(out_size);
}

void SoftmaxExtAscend::LaunchCast(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &workspace,
                                  const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(workspace[workspace.size() - kIndex2]);
  void *ws_addr = cast_ws_size_ != 0 ? workspace[workspace.size() - kIndex2]->device_ptr() : nullptr;
  MS_EXCEPTION_IF_NULL(workspace.back());
  cast_kernel_tensor_->set_device_ptr(workspace.back()->device_ptr());
  transform::aclOpExecutor *executor;
  std::function<void()> release_func;
  std::tie(std::ignore, executor, release_func, std::ignore, std::ignore) = GEN_EXECUTOR_BOOST(
    cast_name_, cast_hash_id_, inputs[kIndex0], cast_kernel_tensor_->dtype_id(), cast_kernel_tensor_.get());
  RUN_OP_API_ASYNC(cast_name_, ws_addr, cast_ws_size_, executor, stream_ptr, release_func);
}

void SoftmaxExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  dim_ = inputs[kIndex1]->GetType()->type_id() != kMetaTypeNone ? inputs[kIndex1]->GetValueWithCheck<int64_t>() : 0;
  is_need_cast_ = inputs[kIndex0]->dtype_id() != outputs[kIndex0]->dtype_id();
  if (is_need_cast_) {
    cast_kernel_tensor_ = outputs[kIndex0]->CloneKernelTensor();
    GetWorkspaceForResize(cast_kernel_tensor_.get(), dim_, outputs[kIndex0]);
    SetWorkspaceForCast(inputs[kIndex0], cast_kernel_tensor_.get());
    ApplyOutputWorkspaceForCast(outputs[kIndex0]);
  } else {
    GetWorkspaceForResize(inputs[kIndex0], dim_, outputs[kIndex0]);
  }
}

bool SoftmaxExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  KernelTensor *input{inputs[kIndex0]};
  if (is_need_cast_) {
    // Launch Cast
    LaunchCast(inputs, workspace, outputs, stream_ptr);
    input = cast_kernel_tensor_.get();
  }
  // Launch Softmax
  ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, input, dim_, outputs[kIndex0]));
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(SoftmaxExt, SoftmaxExtAscend);
}  // namespace kernel
}  // namespace mindspore

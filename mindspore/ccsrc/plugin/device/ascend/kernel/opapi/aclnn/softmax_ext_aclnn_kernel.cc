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
#include "ops/op_utils.h"
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {

size_t SoftmaxExtAscend::ComputeCastOutputSize(const KernelTensor *output) {
  const auto &out_shape = output->GetShapeVector();
  auto num = std::accumulate(out_shape.begin(), out_shape.end(), int64_t(1), std::multiplies<int64_t>());
  auto out_size = abstract::TypeIdSize(output->dtype_id()) * num;
  return out_size;
}

void SoftmaxExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  dim_ = inputs[kIndex1]->GetType()->type_id() != kMetaTypeNone ? inputs[kIndex1]->GetValueWithCheck<int64_t>() : 0;

  is_need_cast_ = inputs[kIndex0]->dtype_id() != outputs[kIndex0]->dtype_id();
  if (is_need_cast_) {
    cast_kernel_tensor_->SetType(outputs[kIndex0]->GetType()->Clone());
    cast_kernel_tensor_->SetShape(outputs[kIndex0]->GetShape()->Clone());
    GetWorkspaceForResize(cast_kernel_tensor_, dim_, outputs[kIndex0]);
    SetWorkspaceForCast(inputs[kIndex0], cast_kernel_tensor_);
    auto cast_out_size = ComputeCastOutputSize(outputs[kIndex0]);
    workspace_size_list_.emplace_back(cast_out_size);
  } else {
    GetWorkspaceForResize(inputs[kIndex0], dim_, outputs[kIndex0]);
  }
}

bool SoftmaxExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (is_need_cast_) {
    // Launch Cast
    MS_EXCEPTION_IF_NULL(workspace[workspace.size() - kIndex2]);
    void *ws_addr = cast_ws_size_ != 0 ? workspace[workspace.size() - kIndex2]->device_ptr() : nullptr;
    MS_EXCEPTION_IF_NULL(workspace.back());
    cast_kernel_tensor_->set_device_ptr(workspace.back()->device_ptr());
    transform::aclOpExecutor *executor;
    std::function<void()> release_func;
    std::tie(std::ignore, executor, release_func, std::ignore, std::ignore) = GEN_EXECUTOR_BOOST(
      cast_name_, cast_hash_id_, inputs[kIndex0], cast_kernel_tensor_->dtype_id(), cast_kernel_tensor_);
    RUN_OP_API_ASYNC(cast_name_, ws_addr, cast_ws_size_, executor, stream_ptr, release_func);
    // Launch Softmax
    ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, cast_kernel_tensor_, dim_, outputs[kIndex0]));
    RunOp(stream_ptr, workspace);
  } else {
    // Launch Softmax
    ParseGenExecutor(GEN_EXECUTOR_BOOST(op_type_, hash_id_, inputs[kIndex0], dim_, outputs[kIndex0]));
    RunOp(stream_ptr, workspace);
  }

  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(SoftmaxExt, SoftmaxExtAscend);
}  // namespace kernel
}  // namespace mindspore

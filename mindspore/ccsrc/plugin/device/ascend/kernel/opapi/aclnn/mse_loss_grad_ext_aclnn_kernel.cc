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
#include "plugin/device/ascend/kernel/opapi/aclnn/mse_loss_grad_ext_aclnn_kernel.h"
#include <vector>
#include <unordered_map>
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/base/types.h"
#include "mindspore/ccsrc/kernel/common_utils.h"

namespace mindspore {
namespace kernel {

void MSELossGradExtAclnnKernelMod::SetExpand(KernelTensor &input_tensor, const std::vector<KernelTensor *> &inputs,
                                             const size_t &input_index, const std::vector<int64_t> &broadcast_shape) {
  input_tensor.SetType(inputs[input_index]->GetType());
  input_tensor.SetShape(std::make_shared<abstract::TensorShape>(broadcast_shape_));
  SetWorkspaceForExpand(inputs[input_index], broadcast_shape_, &input_tensor, expand_count_);
  expand_count_ += 1;
  expand_indices_.emplace_back(input_index);
}

void MSELossGradExtAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                    const std::vector<KernelTensor *> &outputs) {
  auto reduction_imm = static_cast<Reduction>(transform::ConvertKernelTensor<int64_t>(inputs[kIndex3]));
  // transform reduction enum value to corresponding value
  reduction_value_ = ConvertReductionForAclnn(reduction_imm);

  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], inputs[kIndex2], reduction_value_, outputs[kIndex0]);

  expand_count_ = 0;
  ws_count_ = 0;
  expand_indices_.clear();

  const std::vector<int64_t> &input_shape = inputs[kIndex1]->GetShapeVector();
  const std::vector<int64_t> &target_shape = inputs[kIndex2]->GetShapeVector();
  broadcast_shape_ = CalBroadCastShape(input_shape, target_shape);

  if (input_shape != broadcast_shape_) {
    SetExpand(input_expand_, inputs, kIndex1, broadcast_shape_);
  }
  if (target_shape != broadcast_shape_) {
    SetExpand(target_expand_, inputs, kIndex2, broadcast_shape_);
  }

  for (size_t i = 0; i < expand_count_; i++) {
    const size_t &output_size = CalOutputSize(
      broadcast_shape_, mindspore::abstract::TypeIdSize(inputs[expand_indices_[i]]->dtype_id()));
    workspace_size_list_.emplace_back(output_size);
  }
}

bool MSELossGradExtAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &workspace,
                                          const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);

  KernelTensor *input_ptr = inputs[kIndex1];
  KernelTensor *target_ptr = inputs[kIndex2];

  if (expand_count_ > 0) {
    for (size_t i = 0; i < expand_count_; i++) {
      KernelTensor *output_ptr;

      if (expand_indices_[i] == kIndex1) {
        input_expand_.set_device_ptr(workspace[workspace.size() - expand_count_ + i]->device_ptr());
        output_ptr = &input_expand_;
        input_ptr = &input_expand_;
      } else {
        target_expand_.set_device_ptr(workspace[workspace.size() - expand_count_ + i]->device_ptr());
        output_ptr = &target_expand_;
        target_ptr = &target_expand_;
      }

      void *ws_addr;
      if (expand_ws_sizes_[i] != 0) {
        ws_addr = workspace[workspace.size() - expand_count_ - ws_count_ + i]->device_ptr();
      } else {
        ws_addr = nullptr;
      }

      transform::aclOpExecutor *executor;
      std::function<void()> release_func;
      const uint64_t &expand_hash_id = expand_hash_ids_[i];
      KernelTensor *expand_input_ptr = inputs[expand_indices_[i]];
      std::tie(std::ignore, executor, release_func, std::ignore, std::ignore) =
        GEN_EXECUTOR_BOOST(expand_name_, expand_hash_id, expand_input_ptr, broadcast_shape_, output_ptr);
      RUN_OP_API_ASYNC(expand_name_, ws_addr, expand_ws_sizes_[i], executor, stream_ptr, release_func);
    }
  }

  ParseGenExecutor(
    GEN_EXECUTOR_BOOST(op_type_, hash_id_, inputs[kIndex0], input_ptr, target_ptr, reduction_value_, outputs[kIndex0]));

  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(MSELossGradExt, MSELossGradExtAclnnKernelMod);
}  // namespace kernel
}  // namespace mindspore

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

#include "plugin/device/ascend/kernel/internal/pyboost/moe_gating_group_topk.h"

#include "common/kernel.h"

namespace mindspore {
namespace kernel {
internal::InternalOpPtr MoeGatingGroupTopK::CreateKernel(const internal::InputsImmutableInfoList &inputs,
                                                         const internal::OutputsImmutableInfoList &outputs) {
  internal::MoeGatingGroupTopKParam param;
  param.k = k_;
  param.k_group = k_group_;
  param.group_count = group_count_;
  param.group_select_mode = group_select_mode_;
  param.renorm = renorm_;
  param.norm_type = norm_type_;
  param.out_flag = out_flag_;
  param.routed_scaling_factor = routed_scaling_factor_;
  param.eps = eps_;
  return internal::CreateMoeGatingGroupTopKOp(inputs, outputs, param, internal::kInternalMoeGatingGroupTopKOpName);
}

void MoeGatingGroupTopK::Call(const std::shared_ptr<pyboost::OpRunner> &op, const BaseTensorPtr &x_tensor,
                              const std::optional<BaseTensorPtr> &bias_tensor, const int64_t &k, const int64_t &k_group,
                              const int64_t &group_count, const int64_t &group_select_mode, const int64_t &renorm,
                              const int64_t &norm_type, const bool &out_flag, const float &routed_scaling_factor,
                              const float &eps) {
  BaseTensorPtrList inputs = {x_tensor, bias_tensor.has_value() ? bias_tensor.value() : nullptr};
  BaseTensorPtrList outputs = op->outputs();
  internal_inputs_shape_.resize(inputs.size());
  internal_outputs_shape_.resize(outputs.size());
  TransInternalShapes(&internal_inputs_shape_, inputs);
  TransInternalShapes(&internal_outputs_shape_, outputs);
  k_ = static_cast<int32_t>(k);
  k_group_ = static_cast<int32_t>(k_group);
  group_count_ = static_cast<int32_t>(group_count);
  group_select_mode_ = static_cast<int32_t>(group_select_mode);
  renorm_ = static_cast<int32_t>(renorm);
  norm_type_ = static_cast<int32_t>(norm_type);
  out_flag_ = out_flag;
  routed_scaling_factor_ = routed_scaling_factor;
  eps_ = eps;
  auto op_key = CalcInternalOpApiHash(kernel_name_, inputs, k_, k_group_, group_count_, group_select_mode_, renorm_,
                                      norm_type_, out_flag_, routed_scaling_factor_, eps_, outputs);
  GetOrCreateKernel(op, inputs, outputs, op_key);
  LAUNCH_INTERNAL(kernel_name_, op, internal_op_, inputs, outputs, tiling_info_);
}
MS_INTERNAL_KERNEL_INFO_FACTORY_REG(MoeGatingGroupTopK, internal::kInternalMoeGatingGroupTopKOpName,
                                    MoeGatingGroupTopK);
}  // namespace kernel
}  // namespace mindspore

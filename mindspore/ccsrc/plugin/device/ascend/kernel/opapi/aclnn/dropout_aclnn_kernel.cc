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
#include "plugin/device/ascend/kernel/opapi/aclnn/dropout_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <map>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "transform/symbol/acl_rt_symbol.h"
#include "transform/symbol/symbol_utils.h"

namespace mindspore {
namespace kernel {

void DropoutAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "start1--------------------";
  auto keep_prob = inputs[kIndex1];
  MS_EXCEPTION_IF_NULL(keep_prob);
  auto keep_prob_value = static_cast<double>(keep_prob->GetValueWithCheck<float>());
  p_ = 1 - keep_prob_value;
  auto seed0 = inputs[kIndex2];
  MS_EXCEPTION_IF_NULL(seed0);
  seed0_value_ = seed0->GetValueWithCheck<int64_t>();
  auto seed1 = inputs[kIndex3];
  MS_EXCEPTION_IF_NULL(seed1);
  seed1_value_ = seed1->GetValueWithCheck<int64_t>();
  MS_LOG(ERROR) << "GetWorkspaceForResize";
  MS_LOG(ERROR) << "p_:" << p_;
  const bool training = true;
  // auto return_value = GEN_EXECUTOR_CUST(op_type_, inputs[kIndex0], p_, training, seed0_value_, seed1_value_,
  // outputs[kIndex0], outputs[kIndex1]); UpdateWorkspace(return_value);
  GetWorkspaceForResize(inputs[kIndex0], p_, training, seed0_value_, seed1_value_, outputs[kIndex0], outputs[kIndex1]);
  MS_LOG(ERROR) << "end1--------------------";
}

bool DropoutAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                           const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  MS_LOG(ERROR) << "start2--------------------";
  MS_LOG(ERROR) << inputs[kIndex0]->ToString();
  MS_LOG(ERROR) << "p_:" << p_;
  MS_LOG(ERROR) << "seed0_value_:" << seed0_value_;
  MS_LOG(ERROR) << "seed1_value_:" << seed1_value_;
  ParseGenExecutor(GEN_EXECUTOR_BOOST(dropout_gen_mask_, gen_mask_hash_id_, inputs[kIndex0]->GetShapeVector(), p_,
                                      seed0_value_, seed1_value_, outputs[kIndex1]));
  RunOp(stream_ptr, workspace);

  ParseGenExecutor(
    GEN_EXECUTOR_BOOST(dropout_do_mask_, do_mask_hash_id_, inputs[kIndex0], outputs[kIndex1], p_, outputs[kIndex0]));
  MS_LOG(ERROR) << "end2--------------------";
  RunOp(stream_ptr, workspace);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(Dropout, DropoutAscend);
}  // namespace kernel
}  // namespace mindspore

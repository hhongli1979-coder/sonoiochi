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
#include "kernel/ascend/opapi/aclnn/count_nonzero_ext_aclnn_kernel.h"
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

void CountNonZeroExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                             const std::vector<KernelTensor *> &outputs) {
  ClearOpsWorkSpaceList();
  MAKE_SCALAR(0, inputs[kIndex0]->dtype_id(), other_);
  ne_tensor_.SetType(inputs[kIndex0]->GetType());
  ShapeVector shape = inputs[kIndex0]->GetShapeVector();
  ne_tensor_.SetShape(std::make_shared<abstract::TensorShape>(shape));
  const auto axis_opt = inputs[kIndex1]->GetOptionalValueWithCheck<std::vector<int64_t>>();
  if (axis_opt.has_value()) {
    axis_ = axis_opt.value();
  } else {
    axis_ = std::vector<int64_t>{};
  }
  auto input = inputs[kIndex0];
  input = &ne_tensor_;
  GetWorkspaceForResizeNeScalar(inputs[kIndex0], other_, &ne_tensor_);
  GetWorkspaceForResizeReduceSum(input, axis_, keep_dims_, out_dtype_, outputs[kIndex0]);
  const auto &output_size =
    ops::CalOutputSize(inputs[kIndex0]->GetShapeVector(), mindspore::abstract::TypeIdSize(inputs[kIndex0]->dtype_id()));
  workspace_size_list_.emplace_back(output_size);
}

bool CountNonZeroExtAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &workspace,
                                   const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  size_t workspace_offset = LongToSize(SizeToLong(workspace.size()) - SizeToLong(1));
  ne_tensor_.set_device_ptr(workspace[workspace_offset]->device_ptr());
  auto input = inputs[kIndex0];
  input = &ne_tensor_;
  RunOpNeScalar(stream_ptr, workspace, inputs[kIndex0], other_, &ne_tensor_);
  RunOpReduceSum(stream_ptr, workspace, input, axis_, keep_dims_, out_dtype_, outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(CountNonZeroExt, CountNonZeroExtAscend);
}  // namespace kernel
}  // namespace mindspore

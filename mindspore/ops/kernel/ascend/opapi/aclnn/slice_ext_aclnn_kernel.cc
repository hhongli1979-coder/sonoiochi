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
#include "kernel/ascend/opapi/aclnn/slice_ext_aclnn_kernel.h"
#include <algorithm>
#include <vector>
#include <map>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/op_api_convert.h"
#include "kernel/ascend/opapi/aclnn/view/view_utils.h"
#include "mindspore/ops/view/slice_ext_strides_calc.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace kernel {

void SliceExtAscend::UpdateOutputTensorInfo(const std::vector<KernelTensor *> &inputs,
                                            const std::vector<KernelTensor *> &outputs) {
  ops::OldTensorInfoPtr old_info = GetOldTensorInfo(inputs[kIndex0]);
  const auto dim = inputs[kIndex1]->GetValueWithCheck<int64_t>();
  const auto start = inputs[kIndex2]->GetValueWithCheck<int64_t>();
  const auto end = inputs[kIndex3]->GetValueWithCheck<int64_t>();
  const auto step = inputs[kIndex4]->GetValueWithCheck<int64_t>();
  info_ = ops::SliceExtStridesCalc(old_info, dim, start, end, step);
  info_[0]->ori_size = inputs[0]->size();
  outputs[kIndex0]->set_tensor_storage_info(info_[0]);
  GEN_EXECUTOR_FOR_VIEW(op_type_, inputs, outputs);
}

void SliceExtAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &outputs) {
  UpdateOutputTensorInfo(inputs, outputs);
}

bool SliceExtAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                            const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(SliceExt, SliceExtAscend);
}  // namespace kernel
}  // namespace mindspore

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
#include "kernel/ascend/opapi/aclnn/all_reduce_mix_aclnn_kernel.h"

#include <algorithm>
#include <vector>
#include <string>

#include "ir/tensor.h"
#include "runtime/device/kernel_runtime.h"
#include "plugin/res_manager/ascend/collective/ascend_collective_comm_lib.h"

namespace mindspore {
namespace kernel {
namespace all_reduce_mix {
namespace {
constexpr size_t kInputSize = 3;
}  // namespace

void AllReduceMixAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs) {
  if (inputs.size() != kInputSize) {
    MS_LOG(EXCEPTION) << "For AllReduceMix, the input size should be equal to " << kInputSize << ", but got "
                      << inputs.size();
  }

  group_ = inputs[kIndex1]->GetValueWithCheck<std::string>();
  reduction_ = inputs[kIndex2]->GetValueWithCheck<int64_t>();

  GetWorkspaceForResize(inputs[kIndex0], group_, reduction_, outputs[kIndex0]);
}

bool AllReduceMixAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                const std::vector<KernelTensor *> &workspace,
                                const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  RunOp(stream_ptr, workspace, inputs[kIndex0], group_, reduction_, outputs[kIndex0]);

  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AllReduceMix, AllReduceMixAscend);
}
}
}

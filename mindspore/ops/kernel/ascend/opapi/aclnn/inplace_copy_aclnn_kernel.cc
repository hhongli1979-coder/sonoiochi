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
#include "kernel/ascend/opapi/aclnn/inplace_copy_aclnn_kernel.h"
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "kernel/ascend/acl_ir/acl_helper.h"
#include "abstract/ops/primitive_infer_map.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_uvm_interface.h"

namespace mindspore {
namespace kernel {
namespace inplace_copy {

void InplaceCopyAclnnKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) {
  GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1]);
}

bool InplaceCopyAclnnKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &workspace,
                                       const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  static bool is_enable_uvm = common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY") == "1";
  if (is_enable_uvm && inputs[kIndex0]->size() != 0 && inputs[kIndex1]->size() != 0) {
    const auto input_ptr = inputs[kIndex0]->device_ptr();
    const auto output_ptr = inputs[kIndex1]->device_ptr();
    device::ascend::AscendUvmInterface::GetInstance().InplaceCopy(output_ptr, input_ptr, inputs[kIndex0]->size(),
                                                                  stream_ptr, 0);
  } else {
    RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1]);
  }
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(InplaceCopy, InplaceCopyAclnnKernelMod);
}  // namespace inplace_copy
}  // namespace kernel
}  // namespace mindspore

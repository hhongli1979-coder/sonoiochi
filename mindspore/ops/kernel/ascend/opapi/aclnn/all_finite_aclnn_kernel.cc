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
#include "kernel/ascend/opapi/aclnn/all_finite_aclnn_kernel.h"
#include "ir/tensor.h"
#include "utils/log_adapter.h"
#include "runtime/device/kernel_runtime.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"

namespace mindspore {
namespace kernel {
namespace all_finite {
namespace {
static constexpr size_t kAlignSize = 512;
}  // namespace

void AllFiniteAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  std::vector<size_t> ws_list;
  for (const auto &item : inputs) {
    GetWorkspaceForResize(item, outputs[kIndex0]);
    auto cur_ws_list = GetWorkspaceSizeList();
    if (cur_ws_list.empty()) {
      (void)mark_ws_.emplace_back(false);
      continue;
    }
    (void)mark_ws_.emplace_back(true);
    (void)ws_list.emplace_back(cur_ws_list[0]);
  }
  if (!ws_list.empty()) {
    SetWorkspaceSizeList(ws_list);
  }
}

bool AllFiniteAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);

  auto ret = CALL_ASCEND_API(aclrtMemsetAsync, outputs[kIndex0]->device_ptr(), kAlignSize, 0, kAlignSize, stream_ptr);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Call runtime aclrtMemsetAsync error, ret[" << ret << "]";
    return false;
  }
  if (mark_ws_.size() != inputs.size()) {
    MS_LOG(ERROR) << "Workspace marker is not equal to input size, please confirm whether the `resize` interface of "
                     "`AllFinite` has been called.";
    return false;
  }

  size_t ws_index = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    hash_id_ = device::ascend::AclnnHash(op_type_, inputs[i], outputs[kIndex0]);
    auto [executor, release_func] = GetExecutor(inputs[i], outputs[kIndex0]);
    if (mark_ws_[i]) {
      if (workspace.size() <= ws_index) {
        MS_LOG(EXCEPTION) << "Failed to allocate workspace tensor!";
      }
      auto workspace_tensor = workspace[ws_index];
      if (workspace_tensor->size() != workspace_size_list_[ws_index++]) {
        MS_LOG(EXCEPTION) << "Please check 'GetWorkSpaceInfo' and 'Launch' func. Expected workspace size is"
                          << workspace_size_list_[ws_index] << ", but get " << workspace_tensor->size();
      }
      RUN_OP_API_ASYNC(op_type_, workspace_tensor->device_ptr(), workspace_size_list_[ws_index], executor, stream_ptr,
                       release_func);
    } else {
      RUN_OP_API_ASYNC(op_type_, nullptr, 0, executor, stream_ptr, release_func);
    }
  }
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(AllFinite, AllFiniteAscend);
}  // namespace all_finite
}  // namespace kernel
}  // namespace mindspore

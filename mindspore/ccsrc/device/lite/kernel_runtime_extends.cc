/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "device/kernel_runtime.h"

namespace mindspore {
namespace device {
bool KernelRuntime::Run(session::KernelGraph *graph) {
  return false;
}

void KernelRuntime::RunOpAssignMemory(const std::vector<tensor::TensorPtr> &input_tensors,
                                      session::KernelGraph *graph) {}

void KernelRuntime::RunOpAssignInputMemory(const std::vector<tensor::TensorPtr> &input_tensors,
                                           const session::KernelGraph *graph) {}

void KernelRuntime::AssignValueNodeTensor(const ValueNodePtr &value_node, const ValuePtr &node_value,
                                          size_t output_idx) {}

void KernelRuntime::AssignCommunicationNodeInputMem(const AnfNodePtr &node) {}

void KernelRuntime::AssignNodeOutputMem(int flag, const AnfNodePtr &node, int index) {}

void KernelRuntime::AssignStaticMemoryValueNode(session::KernelGraph *graph) {}

void KernelRuntime::AssignDynamicMemory(session::KernelGraph *graph) {}

void KernelRuntime::AssignWorkSpaceMem(int flag, const AnfNodePtr &node) {}

void KernelRuntime::AssignCommunicationNodeOutputMem(int flag, const AnfNodePtr &node) {}

void KernelRuntime::AssignMemory(session::KernelGraph *graph) {}

void KernelRuntime::AssignStaticMemory(session::KernelGraph *graph) {}

void KernelRuntime::RunOpAssignOutputMemory(const AnfNodePtr &kernel) {}

void KernelRuntime::RunOpAssignWorkSpaceMemory(const AnfNodePtr &kernel) {}

void KernelRuntime::AssignStaticMemoryInput(const session::KernelGraph *graph) {}

void KernelRuntime::AssignStaticMemoryOutput(const session::KernelGraph *graph) {}
}  // namespace device
}  // namespace mindspore
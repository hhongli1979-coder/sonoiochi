/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "backend/kernel_compiler/host/host_kernel_build.h"
#include <string>
#include "runtime/device/kernel_runtime.h"
#include "backend/kernel_compiler/host/host_kernel_mod.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/session/kernel_graph.h"
#include "backend/kernel_compiler/common_utils.h"

namespace mindspore {
namespace kernel {
KernelModPtr HostOpBuild(const std::shared_ptr<AnfNode> &anf_node) {
    MS_EXCEPTION_IF_NULL(anf_node);
    std::string op_name = AnfAlgo::GetCNodeName(anf_node);
    auto kernel_mod_ptr = std::make_shared<HostKernelMod>();
    MS_EXCEPTION_IF_NULL(kernel_mod_ptr);
    kernel_mod_ptr->SetAnfNode(anf_node);
    kernel_mod_ptr->SetNodeName(op_name);
    return kernel_mod_ptr;
}
}  // namespace kernel
}  // namespace mindspore

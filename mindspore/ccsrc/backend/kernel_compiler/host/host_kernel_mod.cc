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

#include "backend/kernel_compiler/host/host_kernel_mod.h"

#include <memory>
#include <vector>
#include <string>
#include <algorithm>

#include "runtime/mem.h"
#include "runtime/rt.h"
#include "utils/convert_utils.h"
#include "utils/ms_context.h"
#include "runtime/device/kernel_runtime.h"
#include "runtime/device/ascend/executor/host_dynamic_kernel.h"

using HostDynamicKernel = mindspore::device::ascend::HostDynamicKernel;

namespace mindspore {
namespace kernel {
HostKernelMod::HostKernelMod() {}
HostKernelMod::~HostKernelMod() {}
device::DynamicKernelPtr HostKernelMod::GenDynamicKernel(const CNodePtr &cnode_ptr, void *stream_ptr) {
    auto op_name = AnfAlgo::GetCNodeName(cnode_ptr);
    return std::make_shared<HostDynamicKernel>(stream_ptr, cnode_ptr);
}
}  // namespace kernel
}  // namespace mindspore

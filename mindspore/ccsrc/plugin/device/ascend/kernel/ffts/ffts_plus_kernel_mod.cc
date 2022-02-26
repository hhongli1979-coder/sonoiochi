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

#include "plugin/device/ascend/kernel/ffts/ffts_plus_kernel_mod.h"

#include <algorithm>
#include "runtime/rt.h"
#include "utils/ms_context.h"
#include "plugin/device/ascend/hal/device/ge_runtime/task_info.h"
#include "plugin/device/ascend/hal/device/executor/ai_core_dynamic_kernel.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace kernel {
using FftsPlusTaskInfoPtr = std::shared_ptr<mindspore::ge::model_runner::FftsPlusTaskInfo>;
using AddressPtrList = std::vector<mindspore::kernel::AddressPtr>;
bool FftsPlusKernelMod::Launch(const std::vector<mindspore::kernel::AddressPtr> &inputs,
                               const std::vector<mindspore::kernel::AddressPtr> &workspace,
                               const std::vector<mindspore::kernel::AddressPtr> &outputs, void *stream_ptr) {
  MS_LOG(ERROR) << "FFTS plus kernel not support launch.";
  return false;
}

std::vector<TaskInfoPtr> FftsPlusKernelMod::GenTask(const std::vector<AddressPtr> &inputs,
                                                    const std::vector<AddressPtr> &workspaces,
                                                    const std::vector<AddressPtr> &outputs, uint32_t stream_id) {
  return {};
}

device::DynamicKernelPtr FftsPlusKernelMod::GenDynamicKernel(const CNodePtr &cnode_ptr, void *stream_ptr) {
  MS_LOG(ERROR) << "FFTS plus kernel not support dynamic shape.";
  return nullptr;
}
}  // namespace kernel
}  // namespace mindspore

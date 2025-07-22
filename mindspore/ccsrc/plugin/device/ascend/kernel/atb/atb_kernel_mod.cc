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

#include "plugin/device/ascend/kernel/atb/atb_kernel_mod.h"
#include <algorithm>
#include <vector>
#include <functional>
#include "utils/ms_context.h"

namespace mindspore::kernel {
ATBKernelMod::~ATBKernelMod() { atb::DestroyOperation(op_); }

bool ATBKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  MS_LOG(DEBUG) << "ATBKernelMod Init";
  return true;
}

#include <chrono>
inline int64_t GetTime() {
  auto now_time = std::chrono::steady_clock::now();
  int64_t us_time_stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now_time.time_since_epoch()).count();
  return us_time_stamp;
}

int ATBKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  // auto t0 = GetTime();
  auto ret = KernelMod::Resize(inputs, outputs);
  if (UseSimulationApi()) {
    return ret;
  }
  GetWorkSpaceInfo(inputs, outputs);
  // auto t1 = GetTime();
  // MS_LOG(ERROR) << "atb resize time: " << (t1 - t0) / 1000.0 << " us";
  return ret;
}

void ATBKernelMod::UpdateWorkspace(uint64_t workspace_size) {
  workspace_size_list_.clear();
  workspace_size_list_ = {workspace_size};
}
}  // namespace mindspore::kernel

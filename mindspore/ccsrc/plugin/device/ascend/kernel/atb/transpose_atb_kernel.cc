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

#include "plugin/device/ascend/kernel/atb/transpose_atb_kernel.h"
#include <vector>

namespace mindspore::kernel {
void TransposeATBKernelMod::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  atb::infer::TransposeParam param;
  auto perm = inputs[1]->GetValueWithCheck<std::vector<int64_t>>();
  auto shape = inputs[0]->GetShapeVector();
  for (size_t i = 0; i < perm.size(); ++i) {
    auto value = perm[i] < 0 ? perm[i] + shape.size() : perm[i];
    param.perm.push_back(static_cast<int32_t>(value));
  }

  uint64_t hash_id = device::ascend::AtbHash(param, op_name_);
  if (hash_id != hash_id_) {
    atb::CreateOperation(param, &op_);
    hash_id_ = hash_id;
  }
  param_setter_.SetIndex({0}, {0}).Input(inputs[0]).Output(outputs[0]);
  UpdateWorkspace(device::ascend::GetWorkSpaceSize(op_, param_setter_.variant_pack, param_setter_.stream));
}

#include <chrono>
inline int64_t GetTime() {
  auto now_time = std::chrono::steady_clock::now();
  int64_t us_time_stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now_time.time_since_epoch()).count();
  return us_time_stamp;
}

bool TransposeATBKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  auto t0 = GetTime();
  param_setter_.Update(inputs, outputs);
  device::ascend::Launch(op_, param_setter_.variant_pack, workspace[0]->device_ptr(), workspace_size_list_, stream_ptr);
  auto t1 = GetTime();
  MS_LOG(ERROR) << "TransposeATBKernelMod Launch time: " << (t1 - t0) / 1000.0 << " us";
  return true;
}
MS_ATB_KERNEL_FACTORY_REG(Transpose, TransposeATBKernelMod);
}  // namespace mindspore::kernel

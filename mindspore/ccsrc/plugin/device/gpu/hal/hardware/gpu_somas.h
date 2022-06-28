/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_plugin_DEVICE_GPU_HAL_HARDWARE_GPU_SOMAS_H__
#define MINDSPORE_CCSRC_plugin_DEVICE_GPU_HAL_HARDWARE_GPU_SOMAS_H__

#include <string>
#include "backend/common/somas/somas.h"
#include "runtime/hardware/device_type.h"

namespace mindspore {
namespace device {
namespace gpu {
using KernelGraph = session::KernelGraph;

struct EventPair {
  CNodePtr send_;
  CNodePtr recv_;
};

class GPUSomas : public somas::Somas {
 private:
  bool Initialize() override;
  string GetDeviceName() const override;
  size_t GetAlignSize(size_t original_size) const override;

  bool GetDependExecOrderFlag(const KernelGraph *graph) const override;
  bool GetSkipNopNodeFlag(const KernelGraph *graph) const override;

  bool InitDevSpecControlTensors(const KernelGraph *graph) override;
  bool DevSpecNodeProcess(const KernelGraph *graph) override;
  bool InplaceNodeProcess(const KernelGraph *graph);
  void InitEventInfo(const session::KernelGraph *graph);
  std::map<uintptr_t, EventPair> event_map_;
};
REG_SOMAS_INFO(GPU, DeviceType::kGPU, GPUSomas)
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_plugin_DEVICE_GPU_HAL_HARDWARE_GPU_SOMAS_H__

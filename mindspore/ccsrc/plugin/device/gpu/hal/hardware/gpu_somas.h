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

#include "backend/common/somas/somas.h"

namespace mindspore {
namespace device {
namespace gpu {
using namespace somas;
using namespace session;
class GPUSomas : public Somas {
 private:
  bool initialize() override;
  string GetDeviceName() const override;
  size_t GetAlignSize(size_t original_size) const override;

  bool GetEnableExecOrderFlag(const KernelGraph *graph) const override;
  bool GetEnableSkipNopNodeFlag(const KernelGraph *graph) const override;

  bool InitDevSpecControlInfo(const KernelGraph *graph) override;
  bool DevSpecNodeProcess(const KernelGraph *graph) override;
  bool InplaceNodeProcess(const KernelGraph *graph);
};
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_plugin_DEVICE_GPU_HAL_HARDWARE_GPU_SOMAS_H__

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

#include "plugin/device/gpu/hal/hardware/gpu_somas.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {
bool GPUSomas::initialize() { return true; }

std::string GPUSomas::GetDeviceName() const { return "GPU"; }

size_t GPUSomas::GetAlignSize(size_t original_size) const {
  constexpr size_t alignment = 512;
  size_t aligned_size = (original_size > 0) ? ((original_size + alignment - 1) / alignment) * alignment : 0;
  return aligned_size;
}

bool GPUSomas::GetEnableExecOrderFlag(const session::KernelGraph *graph) const { return false; }

bool GPUSomas::GetEnableSkipNopNodeFlag(const session::KernelGraph *graph) const { return false; }

bool GPUSomas::InitDevSpecControlInfo(const session::KernelGraph *graph) { return true; }

bool GPUSomas::DevSpecNodeProcess(const session::KernelGraph *graph) { return true; }

}  // namespace ascend
}  // namespace device
}  // namespace mindspore
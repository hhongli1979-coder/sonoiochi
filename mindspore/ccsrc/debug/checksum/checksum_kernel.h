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
#ifndef MINDSPORE_MINDSPORE_CCSRC_DEBUG_CHECKSUM_KERNEL_H_
#define MINDSPORE_MINDSPORE_CCSRC_DEBUG_CHECKSUM_KERNEL_H_

#include "utils/ms_utils.h"
#include "runtime/hardware/device_context.h"
#include "ir/dtype/tensor_type.h"

namespace mindspore {
namespace checksum {
using kernel::KernelTensor;
using kernel::KernelTensorPtr;
using mindspore::device::DeviceContext;

class BACKEND_COMMON_EXPORT CheckSumKernel {
 public:
  explicit CheckSumKernel(const DeviceContext *device_context)
      : device_context_(device_context) {
    MS_EXCEPTION_IF_NULL(device_context);
    MS_EXCEPTION_IF_NULL(device_context_->device_res_manager_);
  }
  static bool IsCheckSumSupported(const std::vector<KernelTensor *> &matmul_inputs,
                                  const std::vector<KernelTensor *> &matmul_outputs);
  KernelTensorPtr LaunchKernelAsync(std::vector<KernelTensor *> matmul_inputs,
                                    std::vector<KernelTensor *> matmul_outputs,
                                    const uint32_t stream_id);

 protected:
  KernelTensorPtr GetWorkSpaceDeviceAddress(const std::vector<KernelTensor *> &inputs,
                                            const std::vector<KernelTensor *> &outputs);
  KernelTensorPtr GetOutputDeviceAddress(TypeId dtype_id);
  std::vector<KernelTensorPtr> GetExtraInputsDeviceAddress(KernelTensor * input);
  static const std::set<TypeId> supported_dtype_;
  static const float factor_;
  const DeviceContext *device_context_{nullptr};
};
}  // namespace checksum
}  // namespace mindspore

#endif

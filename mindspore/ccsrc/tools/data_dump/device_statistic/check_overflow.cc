/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "tools/data_dump/device_statistic/check_overflow.h"
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <map>
#include <set>
#include "tools/data_dump/debugger/debugger_utils.h"
#include "runtime/hardware_abstract/stream/multi_stream_controller.h"
#include "runtime/hardware_abstract/device_context/device_context.h"
#include "runtime/hardware_abstract/device_context/device_context_manager.h"
#include "include/common/debug/common.h"
#include "tools/data_dump/device_statistic/kernel_factory.h"
#include "tools/data_dump/device_statistic/mem_manager.h"

namespace mindspore {
namespace datadump {

std::vector<KernelTensor *> CheckOverflowKernel::CheckInputs(std::vector<KernelTensor *> inputs) {
  std::vector<KernelTensor *> check_kernel_tensors;
  static std::set<TypeId> warning_once;

  for (size_t i = 0; i < inputs.size(); i++) {
    MS_EXCEPTION_IF_NULL(inputs[i]);
    auto type = inputs[i]->dtype_id();
    if (supported_dtype_.find(type) != supported_dtype_.end()) {
      check_kernel_tensors.emplace_back(inputs[i]);
    } else {
      if (warning_once.find(type) != warning_once.end()) {
        break;
      } else {
        warning_once.insert(type);
        MS_LOG(WARNING) << "Overflow detection does not support " << TypeIdToType(type) << " !";
      }
    }
  }
  return check_kernel_tensors;
}

KernelTensorPtr CheckOverflowKernel::GetWorkSpaceDeviceAddress(const std::vector<KernelTensor *> &inputs,
                                                           const std::vector<KernelTensor *> &outputs) {
  auto ret = kernel_mod_->Resize(inputs, outputs);
  if (ret) {
    MS_LOG(EXCEPTION) << "Call Resize error, error id is " << ret;
  }
  auto work_space = kernel_mod_->GetWorkspaceSizeList();
  if (!work_space.empty() && work_space[0] != 0) {
    MS_VLOG(VL_DUMP) << "Statistic kernel name is " << kernel_name_ << ", workspace size is " << work_space[0]
                     << ", input shape is " << inputs[0]->GetShapeVector() << ", dtype is "
                     << TypeIdToString(inputs[0]->dtype_id()) << " , StreamId is " << stream_id_;
    MS_EXCEPTION_IF_NULL(device_context_);
    return DumpMemManager::GetInstance().GetWorkSpaceTensorWithoutCache(device_context_, stream_id_, work_space[0]);
  }
  return nullptr;
}

KernelTensorPtr CheckOverflowKernel::LaunchKernelAsync(std::vector<KernelTensor *> inputs,
                                                       const std::uint32_t stream_id) {
  stream_id_ = stream_id;
  std::vector<KernelTensor *> selected_inputs = CheckInputs(inputs);
  if (selected_inputs.empty()) {
    return nullptr;
  }

  // 输出结果显存复用
  auto output_kernel_tensor = GetOutputDeviceAddress(kNumberTypeBool);
  std::vector<KernelTensor *> outputs{output_kernel_tensor.get()};

  // 分配workspace,将GetWorkSpaceDeviceAddress改为了虚函数
  auto workspace = GetWorkSpaceDeviceAddress(inputs, outputs);
  std::vector<KernelTensor *> workspaces;
  if (workspace != nullptr) {
    workspaces.emplace_back(workspace.get());
  }

  MS_EXCEPTION_IF_NULL(kernel_mod_);

  void *stream_ptr = device_context_->device_res_manager_->GetStream(stream_id_);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  // 这个位置需要增加workspace的适配, 第二个参数是workspace
  bool ret = kernel_mod_->Launch(selected_inputs, workspaces, outputs, stream_ptr);
  if (!ret) {
    MS_LOG(EXCEPTION) << "Device cal overflow check, launch " << kernel_name_ << "error";
  }
  return output_kernel_tensor;
}

REGISTER_KERNEL(KCheckOverflow, CheckOverflowKernel);

}  // namespace datadump
}  // namespace mindspore

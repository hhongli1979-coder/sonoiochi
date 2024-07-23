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

#include "plugin/device/ascend/kernel/rts/rt_kernel_build.h"
#include <string>
#include <memory>
#include <algorithm>
#include "plugin/device/ascend/kernel/rts/rt_kernel.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "utils/ms_context.h"
#include "runtime/device/multi_stream_controller.h"

namespace mindspore {
namespace kernel {
KernelModPtr RtOpBuild(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  std::string op_name = common::AnfAlgo::GetCNodeName(anf_node);
  (void)std::transform(op_name.begin(), op_name.end(), op_name.begin(), ::tolower);
  MS_LOG(INFO) << "Op Name(tolower)[" << op_name << "]";
  auto ker_ptr = RtKernelFactory::Create(op_name);
  MS_EXCEPTION_IF_NULL(ker_ptr);
  if (!ker_ptr->Init(anf_node)) {
    MS_LOG(ERROR) << "Rt Op initialize failed!";
    return nullptr;
  }
  const auto &ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  auto &controller = device::MultiStreamController::GetInstance();
  std::function<DeviceEvent *(uint32_t)> lease_event_func = [&controller, device_id](uint32_t event_id) {
    return controller->LeaseEvent(kAscendDevice, device_id, event_id);
  };
  std::function<bool(uint32_t)> return_event_func = [&controller, device_id](uint32_t event_id) {
    return controller->ReturnEvent(kAscendDevice, device_id, event_id);
  };
  ker_ptr->SetEventFunc(lease_event_func, return_event_func);
  return ker_ptr;
}
}  // namespace kernel
}  // namespace mindspore

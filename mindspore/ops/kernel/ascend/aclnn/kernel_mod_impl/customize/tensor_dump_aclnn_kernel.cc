/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/tensor_dump_aclnn_kernel.h"
#include <vector>
#include <iostream>
#include <string>

#include "include/common/callback.h"
#include "include/common/utils/tensor_py.h"
#include "runtime/hardware_abstract/device_context/device_context_manager.h"
#include "runtime/hardware_abstract/utils.h"

namespace mindspore {
namespace kernel {
namespace tensordump {

struct TensorInfo {
  const void *addr;
  TypeId dtype_id;
  ShapeVector shape;
  size_t size;
};

void TensorDumpAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  return;
}

bool TensorDumpAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                              const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  std::vector<TensorInfo> tensor_infos;
  std::string dump_path = inputs[0]->GetValueWithCheck<std::string>();
  auto tensor = inputs[1];
  TensorInfo tensor_info{tensor->device_ptr(), tensor->dtype_id(), tensor->GetShapeVector(), tensor->GetSize()};
  constexpr char kTensorDumpExec[] = "TensorDumpExec";
  static auto tensordumpexec_callback =
    callback::CommonCallback::GetInstance().GetCallback<void, const string &, tensor::TensorPtr>(kTensorDumpExec);
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  device::DeviceContextKey device_key = {device::DeviceType::kAscend, device_id};
  device::DeviceContext *device_context =
    device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(device_key);

  auto callback_func = [dump_path, tensor_info, device_context]() {
    auto shape = tensor_info.shape;
    auto dtype_id = tensor_info.dtype_id;
    mindspore::tensor::TensorPtr out_tensor = tensor::from_spec(dtype_id, shape, device::DeviceType::kCPU);
    size_t host_size = LongToSize(out_tensor->DataNBytes());

    device_context->device_res_manager_->CopyDirectly(out_tensor->data_c(), host_size, tensor_info.addr,
                                                      tensor_info.size, device::CopyType::kD2H);
    MS_VLOG(VL_PRINT_DUMP_V0) << "TensorDump exec by aclcallback, dump path is " << dump_path;
    tensordumpexec_callback(dump_path, out_tensor);
  };

  auto stream_id = device::ascend::AscendStreamMng::GetInstance().GetStreamId(stream_ptr);
  auto ret = device_context->device_res_manager_->LaunchCallback(callback_func, stream_id, true);
  if (!ret) {
    MS_LOG(EXCEPTION) << "Failed to launch callback ops";
  }
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(TensorDump, TensorDumpAscend);
}  // namespace tensordump
}  // namespace kernel
}  // namespace mindspore

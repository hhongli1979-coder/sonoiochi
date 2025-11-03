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

#include "runtime/hardware_abstract/device_context/device_context.h"
#include "runtime/hardware_abstract/device_context/device_context_manager.h"
#include "runtime/hardware_abstract/utils.h"
#include "frontend/jit/ps/parse/resolve.h"
#include "pybind11/pybind11.h"
#include "include/common/utils/tensor_py.h"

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
  MS_LOG(WARNING) << "debug: enter tensordump launch";
  std::vector<TensorInfo> tensor_infos;
  for (auto input : inputs) {
    TensorInfo tensor_info{input->device_ptr(), input->dtype_id(), input->GetShapeVector(), input->GetSize()};
    tensor_infos.push_back(tensor_info);
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);

  device::DeviceContextKey device_key = {device::DeviceType::kAscend, device_id};
  device::DeviceContext *device_context =
    device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(device_key);
  auto stream_id = device::ascend::AscendStreamMng::GetInstance().GetStreamId(stream_ptr);
  auto flag = primitive()->HasAttr("func");
  auto value = primitive()->GetAttr("func");
  py::function py_func;
  if (value && value->IsFromTypeId(FuncGraph::kTypeId)) {
    MS_LOG(WARNING) << "func is python func grap";
    auto fg = value->cast_ptr<FuncGraph>();
    MS_EXCEPTION_IF_NULL(fg);
    auto wrapper_obj = fg->python_obj();
    if (wrapper_obj != nullptr && wrapper_obj->isa<parse::PyObjectWrapper>()) {
      py_func = wrapper_obj->cast_ptr<parse::PyObjectWrapper>()->obj();
    }
  }

  if (flag) {
    MS_LOG(WARNING) << "has func";
  } else {
    MS_LOG(WARNING) << "without func";
  }

  auto callback_func = [tensor_infos, device_id, device_context, py_func]() {
    for (auto tensor_info : tensor_infos) {
      // prepared host tensor
      auto shape = tensor_info.shape;
      auto dtype_id = tensor_info.dtype_id;
      if (dtype_id < kNumberTypeBegin || dtype_id >= kNumberTypeEnd) {
        MS_LOG(WARNING) << "NOT support data type";
        continue;
      }
      mindspore::tensor::TensorPtr out_tensor = tensor::from_spec(dtype_id, shape, device::DeviceType::kCPU);
      size_t host_size = LongToSize(out_tensor->DataNBytes());

      device_context->device_res_manager_->CopyDirectly(out_tensor->data_c(), host_size, tensor_info.addr,
                                                        tensor_info.size, device::CopyType::kD2H);
      py::gil_scoped_acquire acquire;
      // py_func("c++ string", PackTensorToPyObject(out_tensor));
      std::cout << "tensor is  " << out_tensor->ToStringNoLimit() << std::endl;
    }
  };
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

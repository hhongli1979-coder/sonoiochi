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
#include "transform/acl_ir/ms_npu_extension.h"
#include "transform/acl_ir/convert_utils.h"
#include "transform/acl_ir/acl_helper.h"
#include "transform/acl_ir/acl_convert.h"
#include "runtime/pynative/op_runner.h"
#include "mindspore/ops/kernel/common/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore::transform::custom {
MemBlock::MemBlock(size_t size) {
  auto device_context = runtime::OpRunner::GetDeviceContext(kAscendDevice);
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  ptr_ = device_context->device_res_manager_->AllocateMemory(size, stream_id);
  if (ptr_ == nullptr) {
    MS_LOG(EXCEPTION) << "Alloc failed, size:" << size << ", stream_id:" << stream_id;
  }
}

MemBlock::~MemBlock() {
  auto device_context = runtime::OpRunner::GetDeviceContext(kAscendDevice);
  device_context->device_res_manager_->FreeMemory(ptr_);
}

void *CustomUtils::GetCurrentStream() {
  auto device_context = runtime::OpRunner::GetDeviceContext(kAscendDevice);
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  return device_context->device_res_manager_->GetStream(stream_id);
}

bool CustomUtils::IsSimulation() { return !common::GetEnv(kSimulationLevel).empty(); }

aclTensor *CustomUtils::ConvertTensorImpl(const Tensor &api_tensor) {
  auto tensor = std::dynamic_pointer_cast<tensor::Tensor>(api_tensor.impl());
  MS_EXCEPTION_IF_NULL(tensor);
  static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
  if (aclCreateTensor == nullptr) {
    return nullptr;
  }
  auto shape = tensor->shape();
  const auto shape_size = shape.size();
  aclFormat format = ACL_FORMAT_ND;
  switch (shape_size) {
    case kDim3:
      format = ACL_FORMAT_NCL;
      break;
    case kDim4:
      format = ACL_FORMAT_NCHW;
      break;
    case kDim5:
      format = ACL_FORMAT_NCDHW;
      break;
    default:
      format = ACL_FORMAT_ND;
  }
  auto acl_data_type = transform::AclConverter::ConvertType(tensor->data_type());
  auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor->device_address());
  if (device_address->GetMutablePtr() == nullptr) {
    MS_LOG(EXCEPTION) << "The device memory is null, please allocate the device memory for tensor "
                      << tensor->ToString();
  }
  auto [view_shape, strides, offset, ori_dev_shape] =
    transform::AclHelper::GetViewShapeAndStride(tensor, device_address);
  auto acl_tensor = aclCreateTensor(view_shape.data(), view_shape.size(), acl_data_type, strides.data(), offset, format,
                                    ori_dev_shape.data(), ori_dev_shape.size(), device_address->GetMutablePtr());
  return acl_tensor;
}

void CustomUtils::PrintErrorMessage(const std::string &str) { MS_LOG(ERROR) << str; }

void CustomUtils::GetCrossStreamAddressImpl(std::vector<std::pair<uint32_t, void *>> *cross_stream_addresses,
                                            const Tensor &api_tensor) {
  auto tensor = std::dynamic_pointer_cast<tensor::Tensor>(api_tensor.impl());
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->device_address() == nullptr) {
    return;
  }
  auto op_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  auto device_address = std::static_pointer_cast<device::DeviceAddress>(tensor->device_address());
  MS_EXCEPTION_IF_NULL(device_address);
  if (op_stream_id != device_address->stream_id()) {
    (void)cross_stream_addresses->emplace_back(device_address->stream_id(), device_address->GetMutablePtr());
  }
}

void CustomUtils::ProcessCrossStreamAddress(const std::string &op_name,
                                            std::vector<std::pair<uint32_t, void *>> cross_stream_address) {
  // memory_stream_addresses pair : memory_stream_id, address.
  auto device_context = runtime::OpRunner::GetDeviceContext(kAscendDevice);
  auto op_stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  device::MultiStreamController::GetInstance()->Refresh(device_context);

  auto task_id_on_stream =
    device::MultiStreamController::GetInstance()->LaunchTaskIdOnStream(device_context, op_stream_id);
  MS_LOG(DEBUG) << "Launch stream_id:" << op_stream_id << ", task id:" << task_id_on_stream << ", op_name:" << op_name
                << ", cross_stream_addresses size:" << cross_stream_address.size();
  device::MultiStreamController::GetInstance()->RecordEvent(device_context, task_id_on_stream, op_stream_id,
                                                            cross_stream_address);
}

void CustomUtils::PostProcessForCustom(const std::string &op_name,
                                       std::vector<std::pair<uint32_t, void *>> cross_stream_address) {
  static auto sync = MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE);
  if (sync) {
    if (!device::ascend::AscendStreamMng::GetInstance().SyncAllStreams()) {
      MS_LOG(EXCEPTION) << "SyncStream failed for op " << op_name;
    }
  } else {
    CustomUtils::ProcessCrossStreamAddress(op_name, cross_stream_address);
  }
}

}  // namespace mindspore::transform::custom

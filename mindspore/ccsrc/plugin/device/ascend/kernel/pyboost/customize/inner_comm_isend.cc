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

#include "plugin/device/ascend/kernel/pyboost/customize/inner_comm_isend.h"

#include <memory>
#include <tuple>
#include <string>

#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/kernel/hccl/hcom_util.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "plugin/device/ascend/hal/hccl_adapter/hccl_adapter.h"
#include "plugin/device/ascend/hal/device/ascend_event.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

std::pair<uint64_t, ::HcclDataType> GetHcclCount(const PrimitivePtr &primitive, const BaseTensorPtr &tensor_tensor) {
  auto type_id = tensor_tensor->data_type();
  auto shape = tensor_tensor->shape();

  auto hccl_type = HcomUtil::ConvertHcclType(type_id);
  HcomUtil::AdjustShapeByDataType(type_id, &shape);

  uint64_t hccl_count{0};
  // Careful in kReduceScatterOpName
  if (!HcomUtil::GetHcomCount(primitive, {hccl_type}, {shape}, 1, std::nullopt, &hccl_count)) {
    MS_LOG(EXCEPTION) << "GetHcomCount fail!";
  }
  return std::make_pair(hccl_count, hccl_type);
}

void InnerCommIsendAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &tensor_tensor,
                                   const Int64ImmPtr &dst, const StringImmPtr &group, const Int64ImmPtr &tag) {
  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, tensor_tensor);

  // TODO can delete ???
  op->set_outputs({tensor_tensor});
  op->set_output_abs(tensor_tensor->ToAbstract());

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, tensor_tensor, dst, group]() {
    auto device_context = op->device_context();

    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, tensor_tensor);

    auto dst_imm = GetValue<int64_t>(dst);
    const auto &group_str = GetValue<std::string>(group);
    auto device_address = std::static_pointer_cast<device::DeviceAddress>(tensor_tensor->device_address());
    MS_EXCEPTION_IF_NULL(device_address);

    auto comm_stream_id = device_context->device_res_manager_->GetCommunicationStreamID();
    const auto &comm = HcomUtil::GetHcomByGroup(group_str);
    auto stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(comm_stream_id);
    MS_EXCEPTION_IF_NULL(stream_ptr);
    auto [hccl_count, hccl_data_type] = GetHcclCount(op->primitive(), tensor_tensor);
    if (CommUtils::comm_begin_event() == nullptr) {
      auto begin_event = std::make_shared<device::ascend::AscendEvent>(ACL_EVENT_SYNC);
      CommUtils::set_comm_begin_event(begin_event);
    }

    runtime::OpExecutor::DispatchLaunchTask([device_context, op_stream = op->stream_id(), comm_stream_id,
                                             device_address, hccl_count, hccl_data_type, dst_imm, stream_ptr, comm,
                                             begin_event = CommUtils::comm_begin_event()]() {
      runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                         runtime::ProfilerEvent::kPyNativeLaunchTask, "Send", false);
      device_context->device_res_manager_->BindDeviceToCurrentThread(false);
      begin_event->RecordEvent(op_stream);
      begin_event->set_wait_stream(stream_ptr);
      begin_event->WaitEventWithoutReset();

      auto hccl_result = hccl::HcclAdapter::GetInstance().HcclSend(device_address->GetMutablePtr(), hccl_count,
                                                                   hccl_data_type, dst_imm, stream_ptr, comm);
      if (hccl_result != HCCL_SUCCESS) {
        MS_LOG(EXCEPTION) << "HcomSend failed, ret:" << hccl_result;
      }
    });

    // runtime::DeviceAddressUtils::ProcessCrossStreamAddress(op->primitive()->name(), device_context, comm_stream_id,
    //                                                        tensor_tensor);

    MS_LOG(DEBUG) << "Run device task InnerCommIsendAscendCustomize end";
  }));
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

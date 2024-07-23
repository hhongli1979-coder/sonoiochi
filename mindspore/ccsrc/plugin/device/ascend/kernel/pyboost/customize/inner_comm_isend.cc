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
#include <string>
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/hccl/hcom_util.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "plugin/device/ascend/hal/hccl_adapter/hccl_adapter.h"
#include "plugin/device/ascend/hal/hardware/ascend_collective_comm_lib.h"
#include "kernel/pyboost/comm_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void InnerCommIsendAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                   const Int64ImmPtr &dst, const StringImmPtr &group, const Int64ImmPtr &tag) {
  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, input_tensor);

  op->set_outputs({input_tensor});
  op->set_output_abs(input_tensor->ToAbstract());

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, dst, group]() {
    auto device_context = op->device_context();

    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);

    auto dst_imm = GetValue<int64_t>(dst);
    const auto &group_str = GetValue<std::string>(group);
    auto device_address = std::static_pointer_cast<device::DeviceAddress>(input_tensor->device_address());
    MS_EXCEPTION_IF_NULL(device_address);

    auto comm_handle = op->comm_handle();
    auto comm_stream_id = device_context->device_res_manager_->GetCommunicationStreamID();
    auto [hccl_count, hccl_data_type] = HcomUtil::GetHcclCountAndTypeFromTensor(op->primitive(), input_tensor);
    runtime::OpExecutor::DispatchLaunchTask([device_context, op_stream_id = op->stream_id(), comm_handle,
                                             comm_stream_id, hccl_count, hccl_data_type,
                                             data_ptr = device_address->GetMutablePtr(), dst_imm, group_str]() {
      runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                         runtime::ProfilerEvent::kPyNativeLaunchTask, "Send", false);

      CommUtils::GetInstance().SyncOpStream(device_context, op_stream_id, comm_stream_id);
      const auto &comm = device::ascend::AscendCollectiveCommLib::GetInstance().GetHcomByGroup(group_str);
      auto comm_stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(comm_stream_id);
      auto hccl_result =
        hccl::HcclAdapter::GetInstance().HcclSend(data_ptr, hccl_count, hccl_data_type, dst_imm, comm_stream_ptr, comm);
      if (hccl_result != HCCL_SUCCESS) {
        MS_LOG(EXCEPTION) << "HcomSend failed, ret:" << hccl_result;
      }
      comm_handle->RecordEvent(comm_stream_id);
    });
    runtime::DeviceAddressUtils::ProcessCrossStreamAddress(op->primitive()->name(), device_context, comm_stream_id,
                                                           input_tensor);
    comm_handle->UpdateTaskId(comm_stream_id);
    MS_LOG(DEBUG) << "Run device task InnerCommIsendAscendCustomize end";
  }));
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

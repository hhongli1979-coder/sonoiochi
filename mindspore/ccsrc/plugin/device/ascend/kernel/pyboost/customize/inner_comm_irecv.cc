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

#include "plugin/device/ascend/kernel/pyboost/customize/inner_comm_irecv.h"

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
void InnerCommIrecvAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                   const Int64ImmPtr &tag, const Int64ImmPtr &src, const ValueTuplePtr &shape,
                                   const StringImmPtr &group, const std::optional<Int64ImmPtr> &dtype) {
  OpRunner::InferOpOutput(op, input_tensor, tag, src, shape, group, dtype);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), kDefaultStreamIndex, op->outputs());

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, src, group]() {
    auto device_context = op->device_context();

    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, op->outputs());
    const auto &output_tensor = op->output(0);

    auto src_imm = GetValue<int64_t>(src);
    const auto &group_str = GetValue<std::string>(group);
    auto device_address = std::static_pointer_cast<device::DeviceAddress>(output_tensor->device_address());
    MS_EXCEPTION_IF_NULL(device_address);

    auto comm_stream_id = device_context->device_res_manager_->GetCommunicationStreamID();
    const auto &comm = device::ascend::AscendCollectiveCommLib::GetInstance().GetHcomByGroup(group_str);

    auto comm_handle = op->comm_handle();
    auto [hccl_count, hccl_data_type] = HcomUtil::GetHcclCountAndTypeFromTensor(op->primitive(), output_tensor);
    runtime::OpExecutor::DispatchLaunchTask([device_context, op_stream_id = op->stream_id(), comm_handle,
                                             comm_stream_id, data_ptr = device_address->GetMutablePtr(), hccl_count,
                                             hccl_data_type, src_imm, comm]() {
      runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                         runtime::ProfilerEvent::kPyNativeLaunchTask, "Recv", false);

      CommUtils::GetInstance().SyncOpStream(device_context, op_stream_id, comm_stream_id);
      auto comm_stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(comm_stream_id);
      auto hccl_result =
        hccl::HcclAdapter::GetInstance().HcclRecv(data_ptr, hccl_count, hccl_data_type, src_imm, comm_stream_ptr, comm);
      if (hccl_result != HCCL_SUCCESS) {
        MS_LOG(EXCEPTION) << "HcomRecv failed, ret:" << hccl_result;
      }
      comm_handle->RecordEvent(comm_stream_id);
    });

    runtime::DeviceAddressUtils::ProcessCrossStreamAddress(op->primitive()->name(), device_context, comm_stream_id,
                                                           output_tensor);
    comm_handle->UpdateTaskId(comm_stream_id);
    MS_LOG(DEBUG) << "Run device task InnerCommIrecvAscendCustomize end";
  }));
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

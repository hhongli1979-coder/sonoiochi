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

#include "plugin/device/ascend/kernel/pyboost/customize/inner_comm_all_to_all_v.h"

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
namespace {

void GetAllToAllVParam(const ValueTuplePtr &send_numel_list, const ValueTuplePtr &recv_numel_list,
                       hccl::HcclAllToAllVParams *params) {
  const auto &send_numel_list_vec = ConvertValueTupleToVector<int64_t>(send_numel_list);
  const auto &recv_numel_list_vec = ConvertValueTupleToVector<int64_t>(recv_numel_list);

  uint64_t offset = 0;
  for (size_t i = 0; i < send_numel_list_vec.size(); i++) {
    auto count = static_cast<uint64_t>(send_numel_list_vec[i]);
    params->sendcounts.push_back(count);
    params->sdispls.push_back(offset);
    offset += count;
  }
  offset = 0;
  for (size_t i = 0; i < recv_numel_list_vec.size(); i++) {
    auto count = static_cast<uint64_t>(recv_numel_list_vec[i]);
    params->recvcounts.push_back(count);
    params->rdispls.push_back(offset);
    offset += count;
  }
}
}  // namespace

void InnerCommAllToAllVAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                       const StringImmPtr &group, const ValueTuplePtr &send_numel_list,
                                       const ValueTuplePtr &recv_numel_list) {
  OpRunner::InferOpOutput(op, input_tensor, group, send_numel_list, recv_numel_list);

  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), kDefaultStreamIndex, op->outputs());

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, group, send_numel_list, recv_numel_list]() {
      auto device_context = op->device_context();

      PyBoostUtils::MallocOpInputs(device_context, input_tensor);
      PyBoostUtils::MallocOpOutputs(device_context, op->outputs());

      hccl::HcclAllToAllVParams params;
      GetAllToAllVParam(send_numel_list, recv_numel_list, &params);

      const auto &group_str = GetValue<std::string>(group);
      auto comm_stream_id = device_context->device_res_manager_->GetCommunicationStreamID();
      const auto &comm = device::ascend::AscendCollectiveCommLib::GetInstance().GetHcomByGroup(group_str);

      auto comm_handle = op->comm_handle();
      auto hccl_data_type = HcomUtil::ConvertHcclType(input_tensor->data_type());
      auto input_data_ptr = runtime::DeviceAddressUtils::GetDevicePtrFromTensor(input_tensor);
      auto output_data_ptr = runtime::DeviceAddressUtils::GetDevicePtrFromTensor(op->output(0));
      runtime::OpExecutor::DispatchLaunchTask([device_context, op_stream_id = op->stream_id(), comm_handle,
                                               comm_stream_id, input_data_ptr, output_data_ptr, hccl_data_type, params,
                                               comm]() {
        runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                           runtime::ProfilerEvent::kPyNativeLaunchTask, "AllToAllV", false);

        CommUtils::GetInstance().SyncOpStream(device_context, op_stream_id, comm_stream_id);
        auto comm_stream_ptr = device::ascend::AscendStreamMng::GetInstance().GetStream(comm_stream_id);
        auto hccl_result = hccl::HcclAdapter::GetInstance().HcclAllToAllv(input_data_ptr, output_data_ptr, params,
                                                                          hccl_data_type, comm_stream_ptr, comm);
        if (hccl_result != HCCL_SUCCESS) {
          MS_LOG(EXCEPTION) << "HcomRecv failed, ret:" << hccl_result;
        }
        comm_handle->RecordEvent(comm_stream_id);
      });

      runtime::DeviceAddressUtils::ProcessCrossStreamAddress(op->primitive()->name(), device_context, comm_stream_id,
                                                             input_tensor, op->output(0));
      comm_handle->UpdateTaskId(comm_stream_id);
      MS_LOG(DEBUG) << "Run device task InnerCommIrecvAscendCustomize end";
    }));
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

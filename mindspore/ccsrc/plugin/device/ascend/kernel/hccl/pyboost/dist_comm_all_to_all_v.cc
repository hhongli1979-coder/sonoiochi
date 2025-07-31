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

#include "plugin/device/ascend/kernel/hccl/pyboost/dist_comm_all_to_all_v.h"

#include <memory>
#include <string>
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/hccl/hcom_util.h"
#include "plugin/res_manager/ascend/hccl_adapter/hccl_adapter.h"
#include "plugin/device/ascend/kernel/hccl/pyboost/comm_common.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "include/backend/distributed/collective/collective_manager.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"

#ifdef ENABLE_ATB
#include "atb/atb_infer.h"
#include "kernel/ascend/pyboost/atb_utils.h"
#endif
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

std::function<void(const HcclComm &, void *)> CallAllToAllVList(const std::shared_ptr<OpRunner> &op,
                                                                const std::vector<TensorPtr> &output_tensors,
                                                                const TensorPtr &input_tensor,
                                                                const ValueTuplePtr &send_numel_list,
                                                                const ValueTuplePtr &recv_numel_list) {
  MS_LOG(DEBUG) << "Begin";
  hccl::HcclAllToAllVParams params;
  GetAllToAllVParam(send_numel_list, recv_numel_list, &params);
  auto hccl_data_type = HcomUtil::ConvertHcclType(input_tensor->data_type());
  const auto &op_name = op->primitive()->name();
  auto input_data_ptr = GetDevicePtrFromTensor(op_name, input_tensor);
  auto output_data_ptr = GetDevicePtrFromTensor(op_name, op->output(0));
  const auto &recv_numel_list_vec = ConvertValueTupleToVector<int64_t>(recv_numel_list);
  auto launch_func = [op_name, output_tensors, recv_numel_list_vec, input_data_ptr, output_data_ptr, hccl_data_type,
                      params](const HcclComm &hccl_comm, void *comm_stream_ptr) {
    auto hccl_result = hccl::HcclAdapter::GetInstance().HcclAlltoAllV(input_data_ptr, output_data_ptr, params,
                                                                      hccl_data_type, comm_stream_ptr, hccl_comm);
    if (hccl_result != HCCL_SUCCESS) {
      MS_LOG(EXCEPTION) << "HcclAllToAllv failed, ret:" << hccl_result;
    }

    uint64_t offset = 0;
    for (size_t i = 0; i < output_tensors.size(); i++) {
      auto size = output_tensors[i]->Size();
      if (size == 0) {
        continue;
      }
      auto data_ptr = GetDevicePtrFromTensor(op_name, output_tensors[i]);
      auto cp_ret = CALL_ASCEND_API(aclrtMemcpyAsync, data_ptr, size, static_cast<char *>(output_data_ptr) + offset,
                                    size, ACL_MEMCPY_DEVICE_TO_DEVICE, comm_stream_ptr);
      if (cp_ret != EOK) {
        MS_LOG(EXCEPTION) << "aclrtMemcpy failed.";
      }
      offset += size;
    }
  };
  return launch_func;
}
#ifdef ENABLE_ATB
bool RunAllToAllWithATB(const std::shared_ptr<OpRunner> &op, const std::vector<TensorPtr> &output_tensors,
                        const TensorPtr &input_tensor, const Int64ImmPtr &rank_size) {
  PyBoostUtils::MallocOpInputs(op->device_context(), input_tensor);
  PyBoostUtils::MallocOpOutputs(op->device_context(), {output_tensors});
  PyBoostUtils::MallocOpOutputs(op->device_context(), op->outputs());
  auto rank_size_imm = GetValue<int64_t>(rank_size);
  atb::infer::AllToAllParam param;
  param.rank = static_cast<int32_t>(distributed::collective::CollectiveManager::instance()->local_rank_id());
  param.rankSize = static_cast<int32_t>(rank_size_imm);
  param.rankRoot = 0;
  param.backend = "lccl";

  bool atb_succ =
    LaunchAtbSync("all_to_all", &param, op->device_context(), op->stream_id(), {input_tensor}, {op->output(0)});
  return atb_succ;
}

void CopyATBOutputToTensors(const std::shared_ptr<OpRunner> &op, const std::vector<TensorPtr> &output_tensors,
                            const TensorPtr &input_tensor) {
  const auto &op_name = op->primitive()->name();
  auto stream = device::ascend::AscendStreamMng::GetInstance().GetStream(op->stream_id());
  const auto output_data_ptr = GetDevicePtrFromTensor(op_name, op->output(0));

  uint64_t offset = 0;
  for (size_t i = 0; i < output_tensors.size(); i++) {
    auto size = output_tensors[i]->Size();
    if (size == 0) {
      continue;
    }
    auto data_ptr = GetDevicePtrFromTensor(op_name, output_tensors[i]);
    auto cp_ret = CALL_ASCEND_API(aclrtMemcpyAsync, data_ptr, size, static_cast<char *>(output_data_ptr) + offset, size,
                                  ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    if (cp_ret != EOK) {
      MS_LOG(EXCEPTION) << "aclrtMemcpy failed.";
    }
    offset += size;
  }
}
#endif  // ENABLE_ATB
}  // namespace

void DistCommAllToAllVAscendCustomize(const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &outputs,
                                      const TensorPtr &input_tensor, const StringImmPtr &group,
                                      const ValueTuplePtr &send_numel_list, const ValueTuplePtr &recv_numel_list,
                                      const Int64ImmPtr &rank_size) {
  OpRunner::InferOpOutput(op, outputs, input_tensor, group, send_numel_list, recv_numel_list, rank_size);

  std::vector<TensorPtr> output_tensors = ConvertValueTupleToVector<TensorPtr>(outputs);
  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, output_tensors, input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), kDefaultStreamIndex, op->outputs());

#ifdef ENABLE_ATB
  if (RunAllToAllWithATB(op, output_tensors, input_tensor, rank_size)) {
    CopyATBOutputToTensors(op, output_tensors, input_tensor);
    return;
  }
#endif  // ENABLE_ATB

  auto run_func = [op, output_tensors, input_tensor, group, send_numel_list, recv_numel_list, rank_size]() {
    auto device_context = op->device_context();

    PyBoostUtils::MallocOpInputs(device_context, input_tensor);
    PyBoostUtils::MallocOpOutputs(device_context, {output_tensors});
    PyBoostUtils::MallocOpOutputs(device_context, op->outputs());

    // Call AlltoAll for better performance when split_sizes is empty.
    const auto &launch_func = CallAllToAllVList(op, output_tensors, input_tensor, send_numel_list, recv_numel_list);

    auto post_func = [input_tensor, output_tensors, op](const DeviceEventPtr &event, size_t comm_stream_id) {
      runtime::DeviceAddressUtils::ProcessCrossStreamAddressWithEvent(op->primitive()->name(), op->device_context(),
                                                                      comm_stream_id, event, input_tensor,
                                                                      op->output(0), output_tensors);
    };

    CommonCommAscendFunc(op, input_tensor, group, launch_func, post_func);
  };
  CommonCommRunTask(run_func);
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

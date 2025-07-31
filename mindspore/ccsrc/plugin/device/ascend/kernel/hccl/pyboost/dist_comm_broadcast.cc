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

#include "plugin/device/ascend/kernel/hccl/pyboost/dist_comm_broadcast.h"

#include <memory>
#include <string>
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/hccl/hcom_util.h"
#include "plugin/res_manager/ascend/hccl_adapter/hccl_adapter.h"
#include "plugin/device/ascend/kernel/hccl/pyboost/comm_common.h"
#include "include/backend/distributed/collective/collective_manager.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"

#ifdef ENABLE_ATB
#include "atb/atb_infer.h"
#include "kernel/ascend/pyboost/atb_utils.h"
#endif
namespace mindspore {
namespace kernel {
namespace pyboost {
#ifdef ENABLE_ATB
namespace {
bool RunBroadcastWithATB(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor, const Int64ImmPtr &src,
                         const Int64ImmPtr &rank_id) {
  auto src_imm = GetValue<int64_t>(src);
  auto local_rank = GetValue<int64_t>(rank_id);
  if (local_rank == src_imm) {
    PyBoostUtils::MallocOpInputs(op->device_context(), input_tensor);
  } else {
    PyBoostUtils::MallocOpOutputs(op->device_context(), {input_tensor});
  }

  atb::infer::BroadcastParam param;
  param.rank = static_cast<int32_t>(distributed::collective::CollectiveManager::instance()->local_rank_id());
  param.rankSize = static_cast<int32_t>(distributed::collective::CollectiveManager::instance()->local_rank_size());
  param.rankRoot = 0;
  param.backend = "lccl";

  bool atb_succ =
    LaunchAtbSync("broadcast", &param, op->device_context(), op->stream_id(), {input_tensor}, {op->output(0)});
  return atb_succ;
}
}  // namespace
#endif

void DistCommBroadcastAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &tensor,
                                      const Int64ImmPtr &src, const Int64ImmPtr &rank_id, const StringImmPtr &group) {
  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, tensor);
  op->set_outputs({tensor});

#ifdef ENABLE_ATB
  if (RunBroadcastWithATB(op, tensor, src, rank_id)) {
    return;
  }
#endif

  auto run_func = [op, tensor, src, rank_id, group]() {
    auto device_context = op->device_context();
    auto src_imm = GetValue<int64_t>(src);
    auto local_rank = GetValue<int64_t>(rank_id);
    if (local_rank == src_imm) {
      PyBoostUtils::MallocOpInputs(device_context, tensor);
    } else {
      PyBoostUtils::MallocOpOutputs(device_context, {tensor});
    }

    auto [hccl_count, hccl_data_type] = HcomUtil::GetHcclCountAndTypeFromTensor(op->primitive(), tensor);

    const auto &op_name = op->primitive()->name();
    auto input_data_ptr = GetDevicePtrFromTensor(op_name, tensor);
    auto launch_func = [input_data_ptr, hccl_count, hccl_data_type, src_imm](const HcclComm &hccl_comm,
                                                                             void *comm_stream_ptr) {
      auto hccl_result = hccl::HcclAdapter::GetInstance().HcclBroadcast(input_data_ptr, hccl_count, hccl_data_type,
                                                                        src_imm, comm_stream_ptr, hccl_comm);
      if (hccl_result != HCCL_SUCCESS) {
        MS_LOG(EXCEPTION) << "HcclBroadcast failed, ret:" << hccl_result;
      }
    };
    auto post_func = [tensor, op](const DeviceEventPtr &event, size_t comm_stream_id) {
      runtime::DeviceAddressUtils::ProcessCrossStreamAddressWithEvent(op->primitive()->name(), op->device_context(),
                                                                      comm_stream_id, event, tensor);
    };
    CommonCommAscendFunc(op, tensor, group, launch_func, post_func, src_imm);
  };
  CommonCommRunTask(run_func);
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

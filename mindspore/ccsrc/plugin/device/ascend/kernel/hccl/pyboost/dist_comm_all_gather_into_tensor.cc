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

#include "plugin/device/ascend/kernel/hccl/pyboost/dist_comm_all_gather_into_tensor.h"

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
void DistCommAllGatherIntoTensorAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &other_tensor,
                                                const TensorPtr &input_tensor, const Int64ImmPtr &rank_size,
                                                const StringImmPtr &group) {
  OpRunner::InferOpOutput(op, other_tensor, input_tensor, rank_size, group);

  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, other_tensor, input_tensor);
  auto other_shape = other_tensor->shape_c();
  auto op_output_shape = op->output(0)->shape_c();
  MS_LOG(WARNING) << "liuzihan debug input shape 1 " << input_tensor->shape_c() << " op output " << op->output(0)->shape_c() << " other shape " << other_tensor->shape_c();
  other_tensor->set_shape(op_output_shape);
  op->set_outputs({other_tensor});
  auto rank_size_imm = GetValue<int64_t>(rank_size);

  bool enable_atb = false;
  #ifdef ENABLE_ATB
    PyBoostUtils::MallocOpInputs(op->device_context(), input_tensor);
    PyBoostUtils::MallocOpOutputs(op->device_context(), {other_tensor});
    atb::infer::AllGatherParam param;
    param.rank = distributed::collective::CollectiveManager::instance()->local_rank_id();
    param.rankSize = rank_size_imm;
    param.rankRoot = 0;
    param.backend = "lccl";
    other_tensor->set_shape(op->output(0)->shape_c());
    MS_LOG(WARNING) << "liuzihan debug input shape 2 " << input_tensor->shape_c() << " op output " << op->output(0)->shape_c() << " other shape " << other_tensor->shape_c();
    enable_atb = LaunchAtb("all_gather", &param, op->device_context(), op->stream_id(), {input_tensor}, {other_tensor});
    MS_LOG(WARNING) << "liuzihan debug input shape 2 " << input_tensor->shape_c() << " op output " << op->output(0)->shape_c() << " other shape " << other_tensor->shape_c();

    other_tensor->set_shape(other_shape);
  #endif
  if (enable_atb) {
    MS_LOG(WARNING) << "liuzihan debug atb done";
    return;
  }

  auto run_func = [op, other_tensor, input_tensor, group]() {
    PyBoostUtils::MallocOpInputs(op->device_context(), input_tensor);
    PyBoostUtils::MallocOpOutputs(op->device_context(), {other_tensor});
    auto [hccl_count, hccl_data_type] = HcomUtil::GetHcclCountAndTypeFromTensor(op->primitive(), input_tensor);

    const auto &op_name = op->primitive()->name();
    auto input_data_ptr = GetDevicePtrFromTensor(op_name, input_tensor);
    auto output_data_ptr = GetDevicePtrFromTensor(op_name, op->output(0));
    auto launch_func = [input_data_ptr, output_data_ptr, hccl_count, hccl_data_type](const HcclComm &hccl_comm,
                                                                                     void *comm_stream_ptr) {
      auto hccl_result = hccl::HcclAdapter::GetInstance().HcclAllGather(input_data_ptr, output_data_ptr, hccl_count,
                                                                        hccl_data_type, comm_stream_ptr, hccl_comm);
      if (hccl_result != HCCL_SUCCESS) {
        MS_LOG(EXCEPTION) << "HcclAllGather failed, ret:" << hccl_result;
      }
    };

    CommonCommAscendFunc(op, input_tensor, group, launch_func, nullptr);
  };
  CommonCommRunTask(run_func);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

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

#include "plugin/device/ascend/kernel/hccl/pyboost/dist_comm_reduce_scatter_tensor.h"

#include <memory>
#include <string>
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/hccl/hcom_util.h"
#include "plugin/res_manager/ascend/hccl_adapter/hccl_adapter.h"
#include "plugin/res_manager/ascend/collective/ascend_collective_comm_lib.h"
#include "plugin/res_manager/ascend/collective/multi_ascend_collective_comm_lib.h"
#include "plugin/res_manager/ascend/collective/lowlatency_collective_comm_lib.h"
#include "plugin/device/ascend/kernel/hccl/pyboost/comm_common.h"
#include "runtime/collective/collective_comm_lib_loader.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
using AscendCollectiveCommLib = mindspore::device::ascend::AscendCollectiveCommLib;
using MultiAscendCollectiveCommLib = mindspore::device::ascend::MultiAscendCollectiveCommLib;
using CollectiveCommLibLoader = mindspore::device::CollectiveCommLibLoader;
using LowlatencyCollectiveCommLib = mindspore::device::ascend::LowlatencyCollectiveCommLib;

void *InitPlugin(const string &group_name) {
  AscendCollectiveCommLib::GetInstance().DestroyCommunicationGroup(group_name);
  auto loader = std::make_shared<CollectiveCommLibLoader>("liblowlatency_collective.so");
  MS_EXCEPTION_IF_NULL(loader);
  if (!loader->Initialize()) {
    MS_LOG(EXCEPTION) << "Loading LCCL collective library failed";
  }
  auto lowlatency_comm_lib_handle_ = loader->collective_comm_lib_ptr();
  MS_EXCEPTION_IF_NULL(lowlatency_comm_lib_handle_);
  return lowlatency_comm_lib_handle_;
}

std::function<void(const HcclComm &, void *)> LcclReduceScatter(void *input_data_ptr, void *output_data_ptr,
                   size_t hccl_count, HcclDataType hccl_data_type, const HcclReduceOp op_type_enum, 
                   const string &group_name) {
  MS_LOG(WARNING) << "LcclReduceScatter start for group: " << group_name;
  static auto lowlatency_comm_lib_handle_ = InitPlugin(group_name);
  static auto get_lccl_func = DlsymFuncObj(LcclCommunicator, lowlatency_comm_lib_handle_);
  auto reduce_scatter_func = DlsymFuncObj(ReduceScatter, lowlatency_comm_lib_handle_);
  const auto &lccl_ptr = get_lccl_func(group_name);
  auto launch_func = [lccl_ptr, input_data_ptr, output_data_ptr, hccl_count, hccl_data_type, op_type_enum,
                      reduce_scatter_func](const HcclComm &hccl_comm, void *comm_stream_ptr) {
    auto lccl_result = reduce_scatter_func(lccl_ptr, input_data_ptr, output_data_ptr, hccl_count, hccl_data_type,
                                            op_type_enum, comm_stream_ptr);
    if (lccl_result != 0) {
      MS_LOG(EXCEPTION) << "LcclReduceScatter failed, ret:" << lccl_result;
    }
  };
  return launch_func;
}

std::function<void(const HcclComm &, void *)> HcclReduceScatter(void *input_data_ptr, void *output_data_ptr,
                   size_t hccl_count, HcclDataType hccl_data_type, const HcclReduceOp op_type_enum) {
  MS_LOG(INFO) << "HcclReduceScatter start";
  auto launch_func = [input_data_ptr, output_data_ptr, hccl_count, hccl_data_type, op_type_enum]
                       (const HcclComm &hccl_comm, void *comm_stream_ptr) {
    auto hccl_result = hccl::HcclAdapter::GetInstance().HcclReduceScatter(
          input_data_ptr, output_data_ptr, hccl_count, hccl_data_type, op_type_enum, comm_stream_ptr, hccl_comm);
    if (hccl_result != HCCL_SUCCESS) {
      MS_LOG(EXCEPTION) << "HcclReduceScatter failed, ret:" << hccl_result;
    }
  };
  return launch_func;
}
};

void DistCommReduceScatterTensorAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &other_tensor,
                                                const BaseTensorPtr &input_tensor, const Int64ImmPtr &rank_size,
                                                const StringImmPtr &op_type, const StringImmPtr &group) {
  OpRunner::InferOpOutput(op, other_tensor, input_tensor, rank_size, op_type, group);

  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, other_tensor, input_tensor);
  op->set_outputs({other_tensor});
  

  if (common::GetEnv("MS_ENABLE_LCCL_LOG") == "on") {
    const auto &input_shape = input_tensor->shape();
    MS_LOG(ERROR) << "LcclReduceScatter comm data size: " << std::accumulate(input_shape.begin(), input_shape.end(), 
                                                                 static_cast<int64_t>(1), std::multiplies<int64_t>());
  }
  auto lccl_enabled_grpups = MultiAscendCollectiveCommLib::GetInstance().GetLcclEnabledGroups();
  auto enable_lccl_imm = common::GetEnv("MS_ENABLE_LCCL") == "on"
                                  && lccl_enabled_grpups.find(GetValue<string>(group)) != lccl_enabled_grpups.end();
  auto lccl_op_stream_imm = enable_lccl_imm && common::GetEnv("MS_LCCL_STREAM") == "op";

  auto run_func = [op, other_tensor, input_tensor, rank_size, op_type, group, enable_lccl_imm, lccl_op_stream_imm]() {
    auto device_context = op->device_context();
    PyBoostUtils::MallocOpInputs(device_context, input_tensor);
    PyBoostUtils::MallocOpOutputs(device_context, op->outputs());
    auto rank_size_imm = GetValue<int64_t>(rank_size);
    auto [hccl_count, hccl_data_type] =
      HcomUtil::GetHcclCountAndTypeFromTensor(op->primitive(), input_tensor, rank_size_imm);
    auto op_type_enum = HcomUtil::GetHcomReduceOpType(GetValue<std::string>(op_type));

    const auto &op_name = op->primitive()->name();
    auto input_data_ptr = GetDevicePtrFromTensor(op_name, input_tensor);
    auto output_data_ptr = GetDevicePtrFromTensor(op_name, op->output(0));
    const auto &group_name = GetValue<string>(group);  
    auto launch_func = 
      enable_lccl_imm 
      ? LcclReduceScatter(input_data_ptr, output_data_ptr, hccl_count, hccl_data_type, op_type_enum, group_name) 
      : HcclReduceScatter(input_data_ptr, output_data_ptr, hccl_count, hccl_data_type, op_type_enum);

    CommonCommAscendFunc(op, input_tensor, group, launch_func, nullptr, lccl_op_stream_imm);
  };
  CommonCommRunTask(run_func);
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

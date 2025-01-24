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

#include "kernel/cpu/pyboost/customize/dist_comm_scatter.h"
#include <memory>
#include <utility>
#include <string>
#include "kernel/common/pyboost/customize/op_common.h"
#if defined(__linux__) && defined(WITH_BACKEND)
#include "plugin/device/cpu/hal/hardware/ms_collective_comm_lib.h"
#endif

namespace mindspore {
namespace kernel {
#if defined(__linux__) && defined(WITH_BACKEND)
using device::CollectiveOpReduceType::Reduce_Sum;
using device::cpu::kMCCLGlobalGroupName;
using device::cpu::MsCollectiveCommLib;
#endif
namespace pyboost {
void DistCommScatterCPUCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &other_tensor,
                                 const ValueTuplePtr &scatter_list, const Int64ImmPtr &rank_size,
                                 const Int64ImmPtr &src, const Int64ImmPtr &rank_id, const StringImmPtr &group) {
#if defined(__linux__) && defined(WITH_BACKEND)
  OpRunner::InferOpOutput(op, other_tensor, scatter_list, rank_size, src, rank_id, group);
  op->set_outputs({other_tensor});

  auto src_rank = GetValue<int64_t>(src);
  auto local_rank = GetValue<int64_t>(rank_id);
  std::vector<BaseTensorPtr> scatter_tensors = ConvertValueTupleToVector<BaseTensorPtr>(scatter_list);

  auto rank_size_imm = static_cast<size_t>(GetValue<int64_t>(rank_size));
  auto input_shape = other_tensor->shape();
  input_shape[0] = static_cast<int64_t>(input_shape[0] * rank_size_imm);
  BaseTensorPtr input_tensor =
    std::make_shared<tensor::Tensor>(static_cast<TypeId>(other_tensor->data_type_c()), input_shape);
  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, other_tensor, scatter_tensors, input_tensor);

  auto run_func = [op, other_tensor, local_rank, src_rank, group, rank_size_imm, scatter_tensors, input_tensor]() {
    auto device_context = op->device_context();
    MS_LOG(ERROR) << "[LINX] exec device_context done";
    PyBoostUtils::MallocOpInputs(device_context, other_tensor, input_tensor, scatter_tensors);
    MS_LOG(ERROR) << "[LINX] exec MallocOpInputs done";
    const auto &input_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), input_tensor);
    MS_LOG(ERROR) << "[LINX] assign input_address_info done";
    auto in_addr = input_address_info.first;
    MS_LOG(ERROR) << "[LINX] assign in_addr done";
    const auto &scatter_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), scatter_tensors);
    MS_LOG(ERROR) << "[LINX] assign scatter_address_info done";
    const auto &other_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), other_tensor);
    MS_LOG(ERROR) << "[LINX] assign other_address_info done, other_address_info is " << other_address_info;
    auto other_addr = other_address_info.first;
    MS_LOG(ERROR) << "[LINX] assign other_addr done, other_addr is " << other_addr;
    auto out_size = other_addr[0]->size();
    MS_LOG(ERROR) << "[LINX] assign out_size done";
    if (local_rank == src_rank) {
      for (size_t r = 0; r < rank_size_imm; r++) {
        MS_LOG(ERROR) << "[LINX] in for-lopp, r = " << r;
        auto scatter_addr = (scatter_address_info.first)[r]->device_ptr();
        MS_LOG(ERROR) << "[LINX] assign out_size done, scatter_addr is " << scatter_addr;
        auto input_addr = in_addr[0]->device_ptr();
        MS_LOG(ERROR) << "[LINX] assign input_addr done, input_addr is " << input_addr;
        size_t offset = static_cast<size_t>(r * out_size);
        MS_LOG(ERROR) << "[LINX] assign offset done, offset is " << offset;
        auto mem_ret = memcpy(reinterpret_cast<char *>(input_addr) + offset,
                                reinterpret_cast<char *>(scatter_addr), out_size);
        MS_LOG(ERROR) << "[LINX] assign mem_ret done, mem_ret is " << mem_ret;
        if (mem_ret != EOK) {
          MS_LOG(ERROR) << "[LINX] out_size is " << out_size;
          MS_LOG(ERROR) << "[LINX] scatter_addr is " << scatter_addr;
          MS_LOG(ERROR) << "[LINX] input_addr is " << input_addr;
          MS_LOG(ERROR) << "[LINX] offset is " << offset;
          MS_LOG(ERROR) << "[LINX] mem_ret is " << mem_ret;
          MS_LOG(EXCEPTION) << "memcpy_s failed.";
        }
      }
    }
    const auto &group_str = GetValue<std::string>(group);
    MS_LOG(ERROR) << "[LINX] assign group_str done, group_str is " << group_str;
    size_t type_len = GetDataTypeSize(in_addr[0]->dtype_id());
    MS_LOG(ERROR) << "[LINX] assign type_len done, type_len is " << type_len;
    //
    bool ret =
      MsCollectiveCommLib::GetInstance().Scatter(in_addr[0]->device_ptr(), other_addr[0]->device_ptr(),
                                                 out_size / type_len, in_addr[0]->dtype_id(), src_rank, group_str);
    MS_LOG(ERROR) << "[LINX] exec Scatter done, ret is " << ret;
    if (!ret) {
      MS_LOG(ERROR) << "[LINX] in_addr[0]->device_ptr() is " << in_addr[0]->device_ptr();
      MS_LOG(ERROR) << "[LINX] other_addr[0]->device_ptr() is " << other_addr[0]->device_ptr();
      MS_LOG(ERROR) << "[LINX] out_size / type_len is " << out_size / type_len;
      MS_LOG(ERROR) << "in_addr[0]->dtype_id() is " << in_addr[0]->dtype_id();
      MS_LOG(ERROR) << "src_rank is " << src_rank;
      MS_LOG(ERROR) << "group_str is  " << group_str;
      MS_LOG(EXCEPTION) << "Scatter failed.";
    }
  };
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(run_func));
#else
  MS_LOG(EXCEPTION) << "The CPU op scatter is only supported on linux platform.";
#endif
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

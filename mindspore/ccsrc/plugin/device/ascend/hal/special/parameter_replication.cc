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

#include "plugin/device/ascend/hal/special/parameter_replication.h"
#include "hal/device/ascend_stream_manager.h"
#include "hal/hardware/ascend_collective_comm_lib.h"
#include "hal/hccl_adapter/hccl_adapter.h"
#include "transform/symbol/acl_rt_symbol.h"
#include "transform/symbol/symbol_utils.h"
// #include "hal/hardware/ascend_communication_group.h"

namespace mindspore {
namespace device {
namespace ascend {
// In order to do parameters replication, do the following steps:
// 1. Calculate the free memory.
// 2. Calculate number of total parameters and size in bytes of each parameter, whether the device address of the
//    parameter is allocated.
// 3. Exchange free device memory and info of parameters between send/receive size.
// 4. Calculate send/receive buffer size and allocate device memory to send/receive parameters.
// 5. Execute send/receive to copy parameters.
// The format for exchanging free device memory and info of parameters between send/receive size is as bellow:
// +-----------------------------------------------------------------------+
// + uint64_t   | uint64_t    | uint64_t   | uint64_t   | ... | uint64_t   |
// + freeMemory | numOfParams | sizeParam1 | sizeParam2 | ... | sizeParamN |
// +-----------------------------------------------------------------------+
// If parameter K's device address is not allocated, the `sizeParamK` is filled with `uint64_t::max`.

namespace {
uint64_t AlignSize(uint64_t num, uint64_t align_value) { return (num + align_value - 1) / align_value * align_value; }

class DataExchangeInfo {
 public:
  DataExchangeInfo(const std::vector<tensor::TensorPtr> &params, size_t device_free_size) {
    data_.resize(params.size() + kDataExchangeInfoHeadSize);
    data_[0] = device_free_size;
    data_[1] = params.size();

    constexpr int64_t align_value = 8;
    for (size_t i = 0; i < params.size(); ++i) {
      auto &tensor = params[i];
      auto tensor_size = (tensor->device_address() == nullptr || tensor->device_address()->GetMutablePtr() == nullptr)
                           ? kInvalidParamSize
                           : static_cast<uint64_t>(tensor->Size());
      data_[kDataExchangeInfoHeadSize + i] = tensor_size;
      if (tensor_size == kInvalidParamSize) {
        continue;
      }
      auto aligned_value = AlignSize(tensor_size, align_value);
      size_sum_ += aligned_value;
      if (aligned_value > size_max_) {
        size_max_ = aligned_value;
      }
    }
  }

  explicit DataExchangeInfo(const size_t num_params) { data_.resize(kDataExchangeInfoHeadSize + num_params); }

  bool IsParamInfoSame(const DataExchangeInfo &other) {
    if (data_.size() != other.data_.size()) {
      return false;
    }
    // NOTE: data_[0] is free device memory size
    for (size_t i = 1; i < data_.size(); ++i) {
      if (data_[i] != other.data_[i]) {
        return false;
      }
    }
    return true;
  }

  uint64_t GetFreeDevMem() const { return data_[0]; }
  uint64_t GetNumOfParams() const { return data_[1]; }
  uint64_t GetSizeOfParam(int param_idx) { return data_[kDataExchangeInfoHeadSize + param_idx]; }
  uint64_t *GetData() { return data_.data(); }
  uint64_t GetSize() const { return data_.size(); }
  uint64_t GetSizeSum() const { return size_sum_; }
  uint64_t GetSizeMax() const { return size_max_; }

  static constexpr uint64_t kInvalidParamSize = std::numeric_limits<uint64_t>::max();

 private:
  static constexpr size_t kDataExchangeInfoHeadSize = 2;  // freeDeviceMemory + numberOfParameters
  std::vector<uint64_t> data_;
  uint64_t size_sum_ = 0;
  uint64_t size_max_ = 0;
};

int GetRankId() {
  // get rank id
  auto var_rank_id = common::GetEnv("RANK_ID");
  if (var_rank_id.empty()) {
    MS_LOG(EXCEPTION) << "Environment var RANK_ID does not exist";
  }
  int rank_id = 0;
  try {
    rank_id = std::stoi(var_rank_id);
  } catch (...) {
    rank_id = -1;
  }
  if (rank_id < 0) {
    MS_LOG(EXCEPTION) << "Ignore invalid value of environment var RANK_ID: " << var_rank_id;
  }
  return rank_id;
}

int DoExchangeParamInfo(DataExchangeInfo *local_info, DataExchangeInfo *remote_info, int src_rank, int dst_rank,
                        const GeDeviceResManager *res_mgr) {
  constexpr uint32_t default_stream_id = 0;
  size_t xchg_info_size = local_info->GetSize() * sizeof(int64_t);
  void *xchg_dev_ptr = res_mgr->AllocateMemory(xchg_info_size, default_stream_id);
  if (xchg_dev_ptr == nullptr) {
    MS_LOG(ERROR) << "Allocate device memory of size " << xchg_info_size << " failed.";
    return 1;
  }

  auto rank_id = GetRankId();
  auto communicator = AscendCollectiveCommLib::GetInstance().HcclCommunicator("hccl_world_group");
  auto stream_ptr = AscendStreamMng::GetInstance().GetStream(0);

  // exchange info parameter info:
  if (rank_id == src_rank) {
    // send node
    // 1. send local device memory and param info to remote
    if (aclrtMemcpy(xchg_dev_ptr, xchg_info_size, local_info->GetData(), xchg_info_size, ACL_MEMCPY_HOST_TO_DEVICE) !=
        ACL_SUCCESS) {
      MS_LOG(ERROR) << "Copy exchange info from host to device fail.";
      res_mgr->FreeMemory(xchg_dev_ptr);
      return 1;
    }
    hccl::HcclAdapter::GetInstance().HcclSend(xchg_dev_ptr, xchg_info_size, HCCL_DATA_TYPE_INT8, dst_rank, stream_ptr,
                                              communicator);
    (void)res_mgr->SyncStream(0);

    // 2. receive device memory and param info from remote to local
    hccl::HcclAdapter::GetInstance().HcclRecv(xchg_dev_ptr, xchg_info_size, HCCL_DATA_TYPE_INT8, dst_rank, stream_ptr,
                                              communicator);
    (void)res_mgr->SyncStream(0);
    if (aclrtMemcpy(remote_info->GetData(), xchg_info_size, xchg_dev_ptr, xchg_info_size, ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_SUCCESS) {
      MS_LOG(ERROR) << "Copy exchange info from device to host fail.";
      res_mgr->FreeMemory(xchg_dev_ptr);
      return 1;
    }
  } else {
    // receive node
    // 1. receive device memory and param info from remote to local
    hccl::HcclAdapter::GetInstance().HcclRecv(xchg_dev_ptr, xchg_info_size, HCCL_DATA_TYPE_INT8, src_rank, stream_ptr,
                                              communicator);
    (void)res_mgr->SyncStream(0);
    if (aclrtMemcpy(remote_info->GetData(), xchg_info_size, xchg_dev_ptr, xchg_info_size, ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_SUCCESS) {
      MS_LOG(ERROR) << "Copy exchange info from device to host fail.";
      res_mgr->FreeMemory(xchg_dev_ptr);
      return 1;
    }
    // 2. send local device memory and param info to remote
    if (aclrtMemcpy(xchg_dev_ptr, xchg_info_size, local_info->GetData(), xchg_info_size, ACL_MEMCPY_HOST_TO_DEVICE) !=
        ACL_SUCCESS) {
      MS_LOG(ERROR) << "Copy exchange info from host to device fail.";
      res_mgr->FreeMemory(xchg_dev_ptr);
      return 1;
    }
    hccl::HcclAdapter::GetInstance().HcclSend(xchg_dev_ptr, xchg_info_size, HCCL_DATA_TYPE_INT8, src_rank, stream_ptr,
                                              communicator);
    (void)res_mgr->SyncStream(0);
  }
  res_mgr->FreeMemory(xchg_dev_ptr);

  for (size_t i = 0; i < local_info->GetSize(); ++i) {
    MS_VLOG(13005) << "rank " << rank_id << " [" << i << "]=" << local_info->GetData()[i] << "("
                   << remote_info->GetData()[i] << ")";
  }

  if (!local_info->IsParamInfoSame(*remote_info)) {
    return 1;
  }

  return 0;
}

uint64_t GetExchangeBufferSize(const DataExchangeInfo &local_info, const DataExchangeInfo &remote_info) {
  uint64_t min_free_mem_size = std::min({local_info.GetFreeDevMem(), remote_info.GetFreeDevMem()});
  if (local_info.GetSizeMax() > min_free_mem_size) {
    MS_LOG(INFO) << "The free device memory size local(" << local_info.GetFreeDevMem() << ") and remote("
                 << remote_info.GetFreeDevMem() << ") are less than the largest aligned size of parameter "
                 << local_info.GetSizeMax();
    return DataExchangeInfo::kInvalidParamSize;
  }

  return std::min({min_free_mem_size, local_info.GetSizeSum()});
}
}  // namespace

int ParamReplication::CopyParamsInBatches(const std::vector<tensor::TensorPtr> &params, int src_rank, int dst_rank,
                                          size_t xchg_info_size) {
  constexpr uint32_t default_stream_id = 0;
  void *xchg_dev_ptr = res_mgr_->AllocateMemory(xchg_info_size, default_stream_id);
  if (xchg_dev_ptr == nullptr) {
    MS_LOG(ERROR) << "Allocate device memory of size " << xchg_info_size << " failed.";
    return 1;
  }
  auto stream_ptr = AscendStreamMng::GetInstance().GetStream(0);
  auto communicator = AscendCollectiveCommLib::GetInstance().HcclCommunicator("hccl_world_group");

  auto rank_id = GetRankId();
  auto copy_param = [&params, &xchg_dev_ptr, &xchg_info_size, this](size_t beg_idx, bool is_send) -> size_t {
    size_t index = beg_idx;
    uint64_t sum_size = 0;
    while (index < params.size()) {
      auto &tensor = params[index];
      if (tensor->device_address() == nullptr || tensor->device_address()->GetMutablePtr() == nullptr) {
        index += 1;
        continue;
      }
      auto aligned_size = AlignSize(tensor->Size(), 8);
      if (sum_size + aligned_size > xchg_info_size) {
        break;
      }

      void *dst_addr = is_send ? (char *)xchg_dev_ptr + sum_size : tensor->device_address()->GetMutablePtr();
      void *src_addr = is_send ? tensor->device_address()->GetMutablePtr() : (char *)xchg_dev_ptr + sum_size;

      if (aclrtMemcpy(dst_addr, tensor->Size(), src_addr, tensor->Size(), ACL_MEMCPY_DEVICE_TO_DEVICE) != ACL_SUCCESS) {
        res_mgr_->FreeMemory(xchg_dev_ptr);
        MS_LOG(EXCEPTION) << "Copy data from device to device fail.";
      }
      sum_size += aligned_size;
      index += 1;
    }
    return index;
  };

  if (rank_id != src_rank && rank_id != dst_rank) {
    MS_LOG(EXCEPTION) << "Neither source rank(" << src_rank << ") nor destination rank(" << dst_rank
                      << ") matches current rank id(" << rank_id << "), ignore it.";
  }

  size_t index = 0;
  while (index < params.size()) {
    MS_LOG(INFO) << "$$$$$$ loop begin index = " << index << "/" << params.size();
    if (rank_id == src_rank) {
      index = copy_param(index, true);
      MS_LOG(INFO) << "@@@@@@ before send......";
      hccl::HcclAdapter::GetInstance().HcclSend(xchg_dev_ptr, xchg_info_size, HCCL_DATA_TYPE_INT8, dst_rank, stream_ptr,
                                                communicator);
      (void)res_mgr_->SyncStream(0);
      MS_LOG(INFO) << "@@@@@@ after* send......";
    } else {
      MS_LOG(INFO) << "@@@@@@ before recv......";
      hccl::HcclAdapter::GetInstance().HcclRecv(xchg_dev_ptr, xchg_info_size, HCCL_DATA_TYPE_INT8, src_rank, stream_ptr,
                                                communicator);
      (void)res_mgr_->SyncStream(0);
      MS_LOG(INFO) << "@@@@@@ after* recv......";
      index = copy_param(index, false);
    }
    MS_LOG(INFO) << "$$$$$$ loop *end* index = " << index << "/" << params.size();
  }

  res_mgr_->FreeMemory(xchg_dev_ptr);

  return 0;
}

int ParamReplication::CopyParamsOneByOne(const std::vector<tensor::TensorPtr> &params, int src_rank, int dst_rank) {
  constexpr uint32_t default_stream_id = 0;
  auto stream_ptr = AscendStreamMng::GetInstance().GetStream(default_stream_id);
  auto communicator = AscendCollectiveCommLib::GetInstance().HcclCommunicator("hccl_world_group");

  auto rank_id = GetRankId();
  if (rank_id != src_rank && rank_id != dst_rank) {
    MS_LOG(EXCEPTION) << "Neither source rank(" << src_rank << ") nor destination rank(" << dst_rank
                      << ") matches current rank id(" << rank_id << "), ignore it.";
  }

  std::string action = (rank_id == src_rank ? "send" : "recv");

  for (size_t index = 0; index < params.size(); ++index) {
    auto &tensor = params[index];
    MS_LOG(INFO) << "$$$$$$ loop begin index = " << index << "/" << params.size() << " " << action;
    if (rank_id == src_rank) {
      hccl::HcclAdapter::GetInstance().HcclSend(tensor->device_address()->GetMutablePtr(), tensor->Size(),
                                                HCCL_DATA_TYPE_INT8, dst_rank, stream_ptr, communicator);

    } else {
      hccl::HcclAdapter::GetInstance().HcclRecv(tensor->device_address()->GetMutablePtr(), tensor->Size(),
                                                HCCL_DATA_TYPE_INT8, src_rank, stream_ptr, communicator);
    }
    (void)res_mgr_->SyncStream(default_stream_id);
    MS_LOG(INFO) << "$$$$$$ loop *end* index = " << index << "/" << params.size() << " " << action;
  }

  return 0;
}

// return 0 when success, otherwise return 1
int ParamReplication::SendRecv(const std::vector<tensor::TensorPtr> &params, int src_rank, int dst_rank) {
  MS_LOG(INFO) << "Copy parameters start.";
  if (!res_mgr_->BindDeviceToCurrentThread(false)) {
    MS_LOG(ERROR) << "Bind context to current thread failed";
    return 0;
  }
  // auto communicator = AscendCommunicationGroup::
  auto communicator = AscendCollectiveCommLib::GetInstance().HcclCommunicator("hccl_world_group");
  MS_EXCEPTION_IF_NULL(communicator);
  auto stream_ptr = AscendStreamMng::GetInstance().GetStream(0);
  MS_EXCEPTION_IF_NULL(stream_ptr);

  size_t device_hbm_free_size, device_hbm_total_size;
  auto ret = CALL_ASCEND_API(aclrtGetMemInfo, ACL_HBM_MEM, &device_hbm_free_size, &device_hbm_total_size);
  if (ret != ACL_ERROR_NONE || device_hbm_total_size == 0) {
    MS_LOG(EXCEPTION) << "Internal Error: Get Device HBM memory size failed, ret = " << ret
                      << ", total HBM size :" << device_hbm_total_size;
  }

  MS_LOG(INFO) << "device_hbm_free_size=" << device_hbm_free_size / 1024 / 1024
               << "MB, device_hbm_total_size=" << device_hbm_total_size / 1024 / 1024;

  DataExchangeInfo local_info(params, device_hbm_free_size), remote_info(params.size());
  if (DoExchangeParamInfo(&local_info, &remote_info, src_rank, dst_rank, res_mgr_) != 0) {
    return 1;
  }

  size_t xchg_info_size = GetExchangeBufferSize(local_info, remote_info);
  int ret_value = 0;
  if (xchg_info_size == DataExchangeInfo::kInvalidParamSize) {
    ret_value = CopyParamsOneByOne(params, src_rank, dst_rank);
  } else {
    ret_value = CopyParamsInBatches(params, src_rank, dst_rank, xchg_info_size);
  }

  MS_LOG(INFO) << "Copy parameters finish.";
  return ret_value;
}

}  // namespace ascend
}  // namespace device
}  // namespace mindspore
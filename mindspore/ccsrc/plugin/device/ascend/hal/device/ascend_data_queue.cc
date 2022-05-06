/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/hal/device/ascend_data_queue.h"
#include "utils/log_adapter.h"
namespace mindspore {
namespace device {
void CheckRtRetWithError(rtError_t error, const std::string &msg){
  if (error != RT_ERROR_NONE){
    MS_LOG(ERROR) << "Rt error: " << msg << " | Error number: " << error;
  }                        
}

AscendDataQueueDynamic::AscendDataQueueDynamic(const size_t capacity) : DataQueue(capacity), stream_(0), node_info_(nullptr) {
  CheckRtRetWithError(rtStreamCreate(&stream_, 0), "Cuda Create Stream Failed");
  node_info_ = std::make_unique<NodeInfo[]>(capacity);
}

BlockQueueStatus_T AscendDataQueueDynamic::Push(std::vector<DataQueueItem> data) {
  for (size_t i = 0; i < data.size(); i++) {
    auto &item = data[i];
    if (item.data_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Invalid Input: ptr: " << item.data_ptr_ << ", len: " << item.data_len_;
      return ERROR_INPUT;
    }
    void *addr = device_context_->AllocateMemory(item.data_len_);
    CheckRtRetWithError(rtMemcpyAsync(addr, item.data_len_, item.data_ptr_, item.data_len_, RT_MEMCPY_HOST_TO_DEVICE, stream_), "Rt Memcpy Error");
    item.device_addr_ = addr;
  }
  CheckRtRetWithError(rtStreamSynchronize(stream_), "Call rtStreamSynchronize error.");

  node_info_[tail_].data_ = data;
  tail_ = (tail_ + 1) % (capacity_);
  ++size_;
  MS_LOG_WARNING << "wyann push data to dynamic queue: " << data[0].data_len_;
  return SUCCESS;
}

BlockQueueStatus_T AscendDataQueueDynamic::Front(std::vector<DataQueueItem> *data) const {
  for (auto &item : node_info_[head_].data_) {
    host_release_(item.data_ptr_, item.worker_id_);
  }
  *data = node_info_[head_].data_;
  return SUCCESS;
}

BlockQueueStatus_T AscendDataQueueDynamic::Pop() {
  head_ = (head_ + 1) % (capacity_);
  --size_;
  return SUCCESS;
}

bool AscendDataQueueDynamic::Destroy() {
  if (stream_ != nullptr) {
    auto ret = rtStreamDestroy(stream_);
    if (ret == RT_ERROR_NONE) {
      MS_LOG_WARNING << "data queue stream destoryed";
      stream_ = nullptr; 
      return true;
    } else {
      MS_LOG(EXCEPTION) << "Call rtStreamDestroy, ret[" << ret << "]";
      return false;
    }
  }
  return true;
  
}



}  // namespace device
}  // namespace mindspore
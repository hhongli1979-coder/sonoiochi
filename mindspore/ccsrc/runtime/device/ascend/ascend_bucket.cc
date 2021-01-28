/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "runtime/device/ascend/ascend_bucket.h"
#include "runtime/mem.h"
#include "external/hccl/hccl.h"
#include "runtime/device/ascend/ascend_memory_pool.h"
#include "backend/kernel_compiler/hccl/hcom_util.h"
#include "backend/kernel_compiler/hccl/hccl_context.h"
#include "utils/profile.h"

namespace mindspore::device::ascend {
void DestroyEvent(void **event) {
  if (event == nullptr) {
    return;
  }
  if (*event != nullptr) {
    auto ret = rtEventDestroy(*event);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(ERROR) << "Destroy event failed";
    }
    *event = nullptr;
  }
}

AscendBucket::~AscendBucket() {
  DestroyEvent(&wait_event_);
  DestroyEvent(&record_event_);
}

void AscendBucket::FreeDeviceMem(void *dev_ptr) {
  AscendMemoryPool::GetInstance().FreeTensorMem(dev_ptr);
}

void AscendBucket::FreeAllDeviceMem() {
  if (ar_input_addr_ != nullptr) {
    uint8_t *origin_dev_addr = ar_input_addr_ - kMemAlignSize;
    MS_LOG(INFO) << "start free addr:" << (void *)origin_dev_addr;
    FreeDeviceMem(origin_dev_addr);
    ar_input_addr_ = nullptr;
  }
  if (ar_output_addr_ != nullptr) {
    uint8_t *origin_dev_addr = ar_output_addr_ - kMemAlignSize;
    MS_LOG(INFO) << "start to free addr:" << (void *)origin_dev_addr;
    FreeDeviceMem(origin_dev_addr);
    ar_output_addr_ = nullptr;
  }
}

void AscendBucket::CopyTensorToContiguousMemory() {
  for (size_t i = 0; i < bucket_size_; ++i) {
    auto ret =
      rtMemcpyAsync(memcpy_output_addrs_[i].first, memcpy_output_addrs_[i].second, memcpy_input_addrs_[i].first,
                    memcpy_input_addrs_[i].second, RT_MEMCPY_DEVICE_TO_DEVICE, stream_);
    if (ret != RT_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "Launch rtMemcpyAsync failed, ret:" << ret;
    }
  }
}

void AscendBucket::LaunchWaitEvent() {
  auto ret = rtStreamWaitEvent(stream_, wait_event_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "launch rtStreamWaitEvent failed";
  }
}

void AscendBucket::LaunchRecordEvent() {
  auto ret = rtEventRecord(record_event_, stream_);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "launch rtEventRecord failed";
  }
}

void AscendBucket::LaunchAllReduce() {
  if (tensor_type_list_.empty()) {
    MS_LOG(EXCEPTION) << "No tesnor type found";
  }
  auto type = tensor_type_list_[0];
  if (std::any_of(tensor_type_list_.begin(), tensor_type_list_.end(),
                  [&type](TypeId tensor_type) { return type != tensor_type; })) {
    MS_LOG(EXCEPTION) << "allreduce input have different dtype";
  }

  auto iter = CONST_OP_HCOM_DATA_TYPE_MAP.find(type);
  if (iter == CONST_OP_HCOM_DATA_TYPE_MAP.end()) {
    MS_LOG(EXCEPTION) << "unknown data type:" << type;
  }

  uint32_t type_size;
  if (!HcomUtil::GetHcomTypeSize(iter->second, &type_size)) {
    MS_LOG(EXCEPTION) << "get hcom type size fialed";
  }

  if (type_size == 0 || total_size_ % type_size != 0) {
    MS_LOG(EXCEPTION) << "Total_size[" << total_size_ << "],Type_size[" << type_size << "] != 0, fail!";
  }
  auto hccl_count = total_size_ / type_size;

  HcclReduceOp op_type = HcclReduceOp::HCCL_REDUCE_SUM;
  auto hccl_result = HcclAllReduce(ar_input_addr_, ar_output_addr_, hccl_count, iter->second, op_type,
                                   kernel::HcclContext::GetInstance().hccl_comm(), stream_);
  if (hccl_result != HCCL_SUCCESS) {
    MS_LOG(EXCEPTION) << "HcclAllReduce faled, ret:" << hccl_result;
  }
}
}  // namespace mindspore::device::ascend

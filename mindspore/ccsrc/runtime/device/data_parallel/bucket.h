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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_

#include <vector>
#include "ir/anf.h"
#include "runtime/device/device_address.h"
#include "backend/session/kernel_graph.h"

namespace mindspore::device {
class Bucket {
 public:
  Bucket(uint32_t id, uint32_t bucket_size)
      : id_(id),
        bucket_size_(bucket_size),
        full_(false),
        stream_(nullptr),
        wait_event_(nullptr),
        record_event_(nullptr),
        total_size_(0),
        ar_input_addr_(nullptr),
        ar_output_addr_(nullptr) {}
  virtual ~Bucket();

  uint32_t id() const { return id_; }
  bool full() const { return full_; }
  void Launch();
  void Release();
  void AddGradTensor(const tensor::TensorPtr &tensor);
  void set_stream(void *stream) { stream_ = stream; }
  void set_wait_event(void *event) { wait_event_ = event; }
  void set_record_event(void *event) { record_event_ = event; }
  void *wait_event() { return wait_event_; }
  void *record_event() { return record_event_; }

 protected:
  uint32_t id_;
  uint32_t bucket_size_;
  bool full_;
  void *stream_;
  void *wait_event_;
  void *record_event_;

  size_t total_size_;
  uint8_t *ar_input_addr_;
  uint8_t *ar_output_addr_;
  std::vector<tensor::TensorPtr> grad_tensor_list_;
  std::vector<uint8_t *> new_tensor_output_addrs_;
  std::vector<std::pair<uint8_t *, size_t>> memcpy_input_addrs_;
  std::vector<std::pair<uint8_t *, size_t>> memcpy_output_addrs_;
  std::vector<TypeId> tensor_type_list_;

  void AllocateAllReduceAddr();
  void UpdateTensorAddr();
  virtual void LaunchAllReduce() = 0;
  virtual void LaunchWaitEvent() = 0;
  virtual void LaunchRecordEvent() = 0;
  virtual void FreeAllDeviceMem() = 0;
  virtual void FreeDeviceMem(void *dev_ptr) = 0;
  virtual void CopyTensorToContiguousMemory() = 0;
};
}  // namespace mindspore::device
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_DATA_PARALLEL_BUCKET_H_

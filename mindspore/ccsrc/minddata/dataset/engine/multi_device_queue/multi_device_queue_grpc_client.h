/**
 * Copyright 2021 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_GRPC_CLIENT_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_GRPC_CLIENT_H_

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_common.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_request.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_shared_memory.h"
#include "minddata/dataset/util/service.h"
#include "minddata/dataset/util/task_manager.h"

namespace mindspore {
namespace dataset {
/// \brief A GRPC layer to convert BaseRequest into protobuf and send to the MultiDeviceQueue server using gRPC
/// \see MultiDeviceQueueBaseRequest
class MultiDeviceQueueClientGreeter {
 public:
  explicit MultiDeviceQueueClientGreeter(const std::string &hostname, int32_t port);
  ~MultiDeviceQueueClientGreeter() = default;

  /// \brief Send the request to the server
  /// \return Status object
  Status HandleRequest(MultiDeviceQueueBaseRequest *rq);

  /// \brief Attach to shared memory for local client
  /// \note Called after we have established a connection.
  /// \return Status object.
  Status AttachToSharedMemory(bool *local_bypass);

  /// \brief This returns where we attach to the shared memory.
  /// \return Base address of the shared memory.
  const void *SharedMemoryBaseAddr() const { return shm_.SharedMemoryBaseAddr(); }

 private:
  std::shared_ptr<grpc::Channel> channel_;
  std::unique_ptr<MultiDeviceQueueGreeter::Stub> stub_;
  std::string hostname_;
  int32_t port_;
  SharedMemory shm_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_GRPC_CLIENT_H_

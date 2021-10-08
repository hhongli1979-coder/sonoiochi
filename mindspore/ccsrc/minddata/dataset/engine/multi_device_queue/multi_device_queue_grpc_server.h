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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_GRPC_SERVER_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_GRPC_SERVER_H_

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_common.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_request.h"
#include "minddata/dataset/util/allocator.h"
#include "minddata/dataset/util/arena.h"
#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/task_manager.h"

namespace mindspore {
namespace dataset {
/// \brief Server side view of MultiDeviceQueueBaseRequest. Incoming request are in the form of protobuf objects
/// and this class is used to translate from protobuf to structures understood by MultiDeviceQueueServer class.
class MultiDeviceQueueServerRequest : public MultiDeviceQueueBaseRequest {
 public:
  friend class MultiDeviceQueueServerGreeter;
  friend class MultiDeviceQueueServer;
  enum class STATE : int8_t { CREATE = 1, PROCESS = 2, FINISH = 3 };
  MultiDeviceQueueServerRequest()
      : MultiDeviceQueueBaseRequest::MultiDeviceQueueBaseRequest(
          MultiDeviceQueueBaseRequest::RequestType::kRequestUnknown),
        st_(STATE::CREATE),
        responder_(&ctx_) {}

  ~MultiDeviceQueueServerRequest() override = default;

  /// \brief Functor. Used mainly by MultiDeviceQueueServerGreeter class to tag each incoming request and this
  /// functor will translate each protobuf into some form understood by MultiDeviceQueueServer class.
  /// \param svc Async service
  /// \param cq Completion queue
  /// \return Status object
  Status operator()(MultiDeviceQueueGreeter::AsyncService *svc, grpc::ServerCompletionQueue *cq);

  /// \brief Override the base class Print method
  /// \param out
  void Print(std::ostream &out) const override;

 private:
  Status rc_;
  STATE st_;
  grpc::ServerContext ctx_;
  grpc::ServerAsyncResponseWriter<ReplyData> responder_;
};

/// \brief Implementation of MultiDeviceQueueServerGreeter
/// \note It is an async server
/// \see multi_device_queue_grpc.proto
class MultiDeviceQueueServerGreeter final {
 public:
  explicit MultiDeviceQueueServerGreeter(int32_t port);
  virtual ~MultiDeviceQueueServerGreeter();
  bool ReceivedNewRequest() { return received_new_request_ == true; }
  /// \brief Brings up gRPC server
  /// \return none
  Status Run();
  /// \brief Entry function to handle MultiDeviceQueue request
  Status HandleRequest(int32_t worker_id);

  /// \brief This shutdown down the comm layer
  void Shutdown();

 private:
  int32_t port_;
  std::string unix_socket_;
  MultiDeviceQueueGreeter::AsyncService svc_;
  std::unique_ptr<grpc::ServerCompletionQueue> cq_;
  std::unique_ptr<grpc::Server> server_;
  std::atomic<bool> received_new_request_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_GRPC_SERVER_H_

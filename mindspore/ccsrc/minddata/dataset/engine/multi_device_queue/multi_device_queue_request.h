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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_REQ_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_REQ_H_

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "minddata/dataset/core/tensor_row.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_common.h"
#include "minddata/dataset/util/slice.h"
#include "minddata/dataset/util/wait_post.h"

namespace mindspore {
namespace dataset {
class MultiDeviceQueueClient;
/// \brief MultiDeviceQueueClient communicates with MultiDeviceQueueServer using Requests.
class MultiDeviceQueueBaseRequest {
 public:
  // Request types
  enum class RequestType : int16_t {
    kFetchRow = 0,
    kFreeSharedBlock = 1,
    kConnect = 2,
    kConnectReset = 3,
    kInterrupted = 4,
    // Add new request before it.
    kRequestUnknown = 32767
  };

  static int32_t constexpr kTotalRequestTypes = 6;
  const char *kRequestNames[kTotalRequestTypes] = {
    "FetchRow", "FreeSharedBlock", "Connect", "ConnectReset", "Interrupted", "Unknown",
  };

  friend class MultiDeviceQueueClient;
  friend class MultiDeviceQueueServer;
  friend class MultiDeviceQueueClientGreeter;
  friend class MultiDeviceQueueServerRequest;
  friend class MultiDeviceQueueServerGreeter;

  /// \brief Base class of a MultiDeviceQueue request
  /// \param type Type of the request
  explicit MultiDeviceQueueBaseRequest(RequestType type) : type_(type) {
    rq_.set_type(static_cast<int16_t>(type_));
    rq_.set_device_id(-1);
    rq_.set_flag(0);
  }
  virtual ~MultiDeviceQueueBaseRequest() = default;

  /// \brief A print method for debugging
  /// \param out The output stream to write output to
  virtual void Print(std::ostream &out) const { out << "Request type: " << kRequestNames[static_cast<int16_t>(type_)]; }

  /// \brief << Stream output operator overload
  /// \param out reference to the output stream
  /// \param rq reference to the BaseRequest
  /// \return the output stream
  friend std::ostream &operator<<(std::ostream &out, const MultiDeviceQueueBaseRequest &rq) {
    rq.Print(out);
    return out;
  }

  /// \brief Derived class can implement extra work to be done before the request is sent to the server
  virtual Status Prepare() { return Status::OK(); }

  /// \brief Derived class can implement extra work to be done after the server sends the request
  virtual Status PostReply() { return Status::OK(); }

 protected:
  RequestData rq_;   // This is what we send to the server
  ReplyData reply_;  // This is what the server send back

 private:
  RequestType type_;
};

class MultiDeviceQueueFetchRowRequest : public MultiDeviceQueueBaseRequest {
 public:
  explicit MultiDeviceQueueFetchRowRequest(int32_t device_id) : MultiDeviceQueueBaseRequest(RequestType::kFetchRow) {
    rq_.set_device_id(device_id);
  }
  ~MultiDeviceQueueFetchRowRequest() override = default;
  Status RestoreRow(TensorRow *out, const void *baseAddr, int64_t *out_addr);
};

class MultiDeviceQueueFreeSharedBlockRequest : public MultiDeviceQueueBaseRequest {
 public:
  explicit MultiDeviceQueueFreeSharedBlockRequest(int32_t device_id, int64_t addr)
      : MultiDeviceQueueBaseRequest(RequestType::kFreeSharedBlock) {
    rq_.add_buf_data(std::to_string(addr));
    rq_.set_device_id(device_id);
  }
  ~MultiDeviceQueueFreeSharedBlockRequest() override = default;
};

class MultiDeviceQueueConnectRequest : public MultiDeviceQueueBaseRequest {
 public:
  explicit MultiDeviceQueueConnectRequest(int32_t device_id) : MultiDeviceQueueBaseRequest(RequestType::kConnect) {
    rq_.set_device_id(device_id);
  }
  ~MultiDeviceQueueConnectRequest() override = default;

  /// Override the base class function
  Status Prepare() override {
    CHECK_FAIL_RETURN_UNEXPECTED(rq_.device_id() != -1, "Invalid client id");
    return Status::OK();
  }
};

class MultiDeviceQueueConnectResetRequest : public MultiDeviceQueueBaseRequest {
 public:
  explicit MultiDeviceQueueConnectResetRequest(int32_t device_id)
      : MultiDeviceQueueBaseRequest(RequestType::kConnectReset) {
    rq_.set_device_id(device_id);
  }
  ~MultiDeviceQueueConnectResetRequest() override = default;

  /// Override the base class function
  Status Prepare() override {
    CHECK_FAIL_RETURN_UNEXPECTED(rq_.device_id() != -1, "Invalid client id");
    return Status::OK();
  }
};

class MultiDeviceQueueInterruptedRequest : public MultiDeviceQueueBaseRequest {
 public:
  explicit MultiDeviceQueueInterruptedRequest(int32_t device_id)
      : MultiDeviceQueueBaseRequest(RequestType::kInterrupted) {
    rq_.set_device_id(device_id);
  }
  ~MultiDeviceQueueInterruptedRequest() override = default;

  /// Override the base class function
  Status Prepare() override {
    CHECK_FAIL_RETURN_UNEXPECTED(rq_.device_id() != -1, "Invalid client id");
    return Status::OK();
  }
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_REQ_H_

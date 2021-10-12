/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_client.h"
#include <iomanip>
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_grpc_client.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_request.h"
#include "minddata/dataset/util/log_adapter.h"
#include "minddata/dataset/util/task_manager.h"

namespace mindspore {
namespace dataset {
MultiDeviceQueueClient::Builder::Builder() : hostname_(""), port_(0), device_id_(-1) {}

Status MultiDeviceQueueClient::Builder::Build(std::shared_ptr<MultiDeviceQueueClient> *out) {
  RETURN_UNEXPECTED_IF_NULL(out);
  RETURN_IF_NOT_OK(SanityCheck());
  *out = std::make_shared<MultiDeviceQueueClient>(hostname_, port_, device_id_, queue_name_, send_epoch_end_);
  return Status::OK();
}

Status MultiDeviceQueueClient::Builder::SanityCheck() {
  CHECK_FAIL_RETURN_SYNTAX_ERROR(!hostname_.empty(), "hostname must not be empty.");
  CHECK_FAIL_RETURN_SYNTAX_ERROR(port_ >= kMinLegalPort,
                                 "Port " + std::to_string(port_) + " must be in range (1025..65535).");
  CHECK_FAIL_RETURN_SYNTAX_ERROR(port_ <= kMaxLegalPort,
                                 "Port " + std::to_string(port_) + " must be in range (1025..65535).");
  CHECK_FAIL_RETURN_SYNTAX_ERROR(hostname_ == "127.0.0.1", "client has to be on the same host with server.");
  CHECK_FAIL_RETURN_UNEXPECTED(device_id_ >= 0, "Device id " + std::to_string(device_id_) + "must be in range [0..7].");
  CHECK_FAIL_RETURN_UNEXPECTED(device_id_ <= 7, "Device id " + std::to_string(device_id_) + "must be in range [0..7].");
  CHECK_FAIL_RETURN_SYNTAX_ERROR(!queue_name_.empty(), "queue name must not be empty.");

  return Status::OK();
}

// Constructor
MultiDeviceQueueClient::MultiDeviceQueueClient(std::string hostname, int32_t port, int32_t device_id,
                                               std::string queuename, bool send_epoch_end)
    : device_id_(device_id),
      queue_name_(std::move(queuename)),
      local_bypass_(false),
      send_epoch_end_(send_epoch_end),
      connected_(false) {
  comm_ = std::make_shared<MultiDeviceQueueClientGreeter>(hostname, port);
  is_profiling_enabled_ = false;
#ifdef ENABLE_TDTQUE
  tdtInstancePtr_ = std::make_shared<TdtPlugin>(queue_name_, device_id_);
#endif
}

MultiDeviceQueueClient::~MultiDeviceQueueClient() {
  if (device_id_ != -1 && connected_) {
    try {
      // Send a message to the server, saying I am done.
      MultiDeviceQueueConnectResetRequest rq(device_id_);
      Status rc = comm_->HandleRequest(&rq);
      if (rc.IsOk()) {
        MS_LOG(INFO) << "Client " << device_id_ << " disconnects from server successful";
        connected_ = false;
      }
    } catch (const std::exception &e) {
      // Can't do anything in destructor. So just log the error.
      MS_LOG(ERROR) << e.what();
    }
  }
}

// print method for display client details
void MultiDeviceQueueClient::Print(std::ostream &out) const { out << "Client id: " << GetDeviceId() << std::endl; }

Status MultiDeviceQueueClient::Init() {
  RETURN_IF_NOT_OK(vg_.ServiceStart());

  // Say hello to the server
  MultiDeviceQueueConnectRequest rq(device_id_);
  RETURN_IF_NOT_OK(comm_->HandleRequest(&rq));
  MS_LOG(INFO) << "Client " << device_id_ << " connects to server successful";
  connected_ = true;
  // Attach to the shared memory for future communication
  RETURN_IF_NOT_OK(comm_->AttachToSharedMemory(&local_bypass_));
  return Status::OK();
}

Status MultiDeviceQueueClient::Run() {
  Status rc = Init();

  if (rc.IsError()) {
    MS_LOG(ERROR) << "Failed to init MultiDeviceQueueClient!";
    MS_LOG(ERROR) << rc;
    return rc;
  }
  MS_LOG(INFO) << *this << std::endl;

  do {
    RETURN_IF_INTERRUPTED();
    TensorRow row;
    // Fetch one tensor row from the server
    RETURN_IF_NOT_OK(GetRow(&row));
    if (row.eof()) {
      MS_LOG(INFO) << "EOF is received. End this process";
      break;
    }
    // Push this tensor row to the device on Ascend, or log this tensor row on CPU
    RETURN_IF_NOT_OK(PushRow(row));
  } while (true);

  // The listener thread is blocked on a shared message queue. It will be waken up by
  // the parent process which will send an interrupt message to it, and this program
  // will exit.
  // RETURN_IF_NOT_OK(vg_.join_all());
  return Status::OK();
}

Status MultiDeviceQueueClient::GetRow(TensorRow *out) const {
  RETURN_UNEXPECTED_IF_NULL(out);
  MultiDeviceQueueFetchRowRequest rq(device_id_);
  RETURN_IF_NOT_OK(comm_->HandleRequest(&rq));
  int64_t mem_addr;
  Status rc = rq.RestoreRow(out, comm_->SharedMemoryBaseAddr(), &mem_addr);
  // Free the memory by sending a request back to the server.
  if (mem_addr != -1) {
    MultiDeviceQueueFreeSharedBlockRequest mfree_req(device_id_, mem_addr);
    Status rc2 = comm_->HandleRequest(&mfree_req);
    if (rc.IsOk() && rc2.IsError()) {
      rc = rc2;
    }
  }
  return rc;
}

#ifdef ENABLE_TDTQUE
Status MultiDeviceQueueClient::PushRow(const TensorRow &row) {
  // host push
  //  if eoe and stop_send -> special host push
  Status rc;
  int32_t tdt_cost = 0;
  MS_LOG(INFO) << "hotsPush (device_id: " << device_id_ << ") Row:" << row;

  // eoe signal
  if (row.eoe() && send_epoch_end_) {
    rc = tdtInstancePtr_->hostPush(row, true, queue_name_, is_profiling_enabled_, tdt_cost,
                                   ACL_TENSOR_DATA_END_OF_SEQUENCE);
  } else {
    rc = tdtInstancePtr_->hostPush(row, true, queue_name_, is_profiling_enabled_, tdt_cost);
  }
  if (rc.IsOk()) {
    MS_LOG(INFO) << "hotsPush (device_id: " << device_id_ << ") was successful.";
  } else {
    MS_LOG(ERROR) << "hotsPush (device_id: " << device_id_ << ") returned error status: " << rc;
  }
  return rc;
}
#else
Status MultiDeviceQueueClient::PushRow(const TensorRow &row) {
  MS_LOG(INFO) << "Client " << device_id_ << " fetched row from the server";
  MS_LOG(INFO) << row << std::endl;
  return Status::OK();
}
#endif

Status MultiDeviceQueueClient::Interrupted() {
  MultiDeviceQueueInterruptedRequest rq(device_id_);
  Status rc = comm_->HandleRequest(&rq);
  if (rc.IsOk()) {
    MS_LOG(INFO) << "Client " << device_id_ << " successfully sent interrupted signal";
  }
  return rc;
}
}  // namespace dataset
}  // namespace mindspore

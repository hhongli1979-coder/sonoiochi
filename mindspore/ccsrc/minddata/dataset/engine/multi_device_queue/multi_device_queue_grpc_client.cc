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
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_grpc_client.h"
#include <chrono>

namespace mindspore {
namespace dataset {
MultiDeviceQueueClientGreeter::MultiDeviceQueueClientGreeter(const std::string &hostname, int32_t port)
    : hostname_(std::move(hostname)), port_(port) {
  grpc::ChannelArguments args;
  // We need to bump up the message size to unlimited. The default receiving
  // message limit is 4MB which is not big enough.
  args.SetMaxReceiveMessageSize(-1);
  MS_LOG(INFO) << "Hostname: " << hostname_ << ", port: " << std::to_string(port_);
  // Try connect locally to the unix_socket
  std::string target = "unix://" + PortToMultiDeviceQueueUnixSocketPath(port);
  channel_ = grpc::CreateCustomChannel(target, grpc::InsecureChannelCredentials(), args);
  stub_ = MultiDeviceQueueGreeter::NewStub(channel_);
}

Status MultiDeviceQueueClientGreeter::AttachToSharedMemory(bool *local_bypass) {
  *local_bypass = false;
  int err;
  SharedMemory::shm_key_t shm_key = PortToMultiDeviceQueueFtok(port_, &err);
  if (shm_key == (key_t)-1) {
    std::string errMsg = "Ftok failed with errno " + std::to_string(err);
    RETURN_STATUS_UNEXPECTED(errMsg);
  }
  shm_.SetPublicKey(shm_key);
  RETURN_IF_NOT_OK(shm_.Attach());
  *local_bypass = true;
  return Status::OK();
}

Status MultiDeviceQueueClientGreeter::HandleRequest(MultiDeviceQueueBaseRequest *base_rq) {
  // If there is anything extra we need to do before we send.
  RETURN_IF_NOT_OK(base_rq->Prepare());
  void *tag;
  bool ok;
  grpc::Status rc;
  grpc::ClientContext ctx;
  grpc::CompletionQueue cq;
  // One minute timeout
  auto deadline = std::chrono::system_clock::now() + std::chrono::seconds(60);
  ctx.set_deadline(deadline);
  std::unique_ptr<grpc::ClientAsyncResponseReader<ReplyData>> rpc =
    stub_->PrepareAsyncMultiDeviceQueueRequest(&ctx, base_rq->rq_, &cq);
  rpc->StartCall();
  // Last step is to tag the request.
  rpc->Finish(&base_rq->reply_, &rc, base_rq);
  // Wait until we got the reply from the server
  auto success = cq.Next(&tag, &ok);
  CHECK_FAIL_RETURN_UNEXPECTED(success, "Expect successful");
  CHECK_FAIL_RETURN_UNEXPECTED(tag == base_rq, "Expect the same tag");
  CHECK_FAIL_RETURN_UNEXPECTED(ok, "Expect successful");
  if (rc.ok()) {
    Status remote_rc(static_cast<StatusCode>(base_rq->reply_.rc()), base_rq->reply_.msg());
    RETURN_IF_NOT_OK(remote_rc);
    // Similarly any extra work to do before we return back to the client.
    RETURN_IF_NOT_OK(base_rq->PostReply());
  } else {
    auto error_code = rc.error_code();
    RETURN_STATUS_UNEXPECTED(rc.error_message() + ". GRPC Code " + std::to_string(error_code));
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore

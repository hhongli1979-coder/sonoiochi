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

#include "ps/server/http_comm.h"

namespace mindspore {
namespace ps {
void HttpComm::Init(const std::string &ip, std::int16_t port) {
  MS_LOG(INFO) << "Initialize http server. ip:" << ip << ", port:" << port;
  http_server_ = std::make_shared<core::HttpServer>(ip, port);
  MS_EXCEPTION_IF_NULL(http_server_);
  return;
}

void HttpComm::Start() {
  MS_EXCEPTION_IF_NULL(http_server_);
  running_thread_ = std::thread([&]() {
    try {
      http_server_->Start();
    } catch (const std::exception &e) {
      MsException::Instance().SetException();
    }
  });
  return;
}

void HttpComm::Stop() {
  MS_EXCEPTION_IF_NULL(http_server_);
  http_server_->Stop();
}

void HttpComm::SetMsgHandler(const std::string &name, MsgHandler handler) {
  msg_handlers_[name] = handler;
  http_msg_handlers_[name] = std::bind(
    [&](std::shared_ptr<HttpMessageHandler> http_msg) -> void {
      std::shared_ptr<Message> msg = std::make_shared<HttpMsg>(http_msg);
      thread_pool_->Submit(msg_handlers_[name], msg);
      return;
    },
    std::placeholders::_1);
  std::string url = "/";
  url += name;
  bool is_succeed = http_server_->RegisterRoute(url, &http_msg_handlers_[name]);
  if (!is_succeed) {
    MS_LOG(EXCEPTION) << "Http server register handler for url " << url << " failed.";
  }
}

void HttpComm::Respond(unsigned char *rsp_data, size_t rsp_len, std::shared_ptr<Message> req_msg) {
  if (rsp_data == nullptr || req_msg == nullptr) {
    MS_LOG(ERROR) << "Http responding input invalid.";
    return;
  }
  auto http_msg = std::dynamic_pointer_cast<HttpMsg>(req_msg);
  if (http_msg == nullptr) {
    MS_LOG(ERROR) << "req_msg is not a class of HttpMsg. Http responding failed.";
    return;
  }
  http_msg->HttpRespond(rsp_data, rsp_len, kHttpSuccess);
}
}  // namespace ps
}  // namespace mindspore
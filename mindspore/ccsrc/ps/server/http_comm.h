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

#ifndef MINDSPORE_CCSRC_PS_SERVER_HTTP_COMM_H_
#define MINDSPORE_CCSRC_PS_SERVER_HTTP_COMM_H_

#include <thread>
#include <string>
#include <unordered_map>
#include "ps/core/http_server.h"
#include "ps/core/http_message_handler.h"
#include "ps/server/http_msg.h"
#include "ps/server/communicator.h"

namespace mindspore {
namespace ps {
class HttpComm : public Communicator {
 public:
  HttpComm(const std::shared_ptr<ThreadPool> &thread_pool) : Communicator(thread_pool), http_server_(nullptr) {}
  ~HttpComm() = default;
  void Init(const std::string &ip, std::int16_t port) override;
  void Start() override;
  void Stop() override;
  void SetMsgHandler(const std::string &name, MsgHandler handler) override;
  void Respond(unsigned char *rsp_data, size_t rsp_len, std::shared_ptr<Message> req_msg) override;

 private:
  std::shared_ptr<core::HttpServer> http_server_;
  std::unique_ptr<std::thread> http_server_thread_;
  std::unordered_map<std::string, ServerHttpMsgHandlerFunc> http_msg_handlers_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_HTTP_COMM_H_
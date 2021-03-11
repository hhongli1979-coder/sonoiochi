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

#ifndef MINDSPORE_CCSRC_PS_SERVER_COMMUNICATOR_H_
#define MINDSPORE_CCSRC_PS_SERVER_COMMUNICATOR_H_

#include <string>
#include <thread>
#include <unordered_map>
#include "ps/thread_pool/thread_pool.h"
#include "ps/common/common.h"
#include "ps/server/message.h"
#include "ps/core/server_node.h"

namespace mindspore {
namespace ps {
class Communicator {
 public:
  Communicator(const std::shared_ptr<ThreadPool> &thread_pool) : thread_pool_(thread_pool) {}
  virtual ~Communicator() = default;
  virtual void Init(const std::string &ip, std::int16_t port) = 0;
  virtual void Start() = 0;
  virtual void Stop() = 0;
  virtual void SetMsgHandler(const std::string &name, MsgHandler handler) = 0;
  virtual void Respond(unsigned char *rsp_data, size_t rsp_len, std::shared_ptr<Message> req_msg = nullptr) = 0;
  void WaitForEnd() { running_thread_.join(); }

 protected:
  std::shared_ptr<ThreadPool> thread_pool_;
  std::unordered_map<std::string, MsgHandler> msg_handlers_;
  std::thread running_thread_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_COMMUNICATOR_H_
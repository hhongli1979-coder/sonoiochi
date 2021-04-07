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

#ifndef MINDSPORE_CCSRC_PS_CORE_COMMUNICATOR_COMMUNICATOR_BASE_H_
#define MINDSPORE_CCSRC_PS_CORE_COMMUNICATOR_COMMUNICATOR_BASE_H_

#include <string>
#include <memory>
#include <unordered_map>
#include <functional>
#include <thread>

#include "ps/core/communicator/message_handler.h"
#include "utils/log_adapter.h"
#include "ps/core/communicator/http_message_handler.h"
#include "ps/core/communicator/tcp_server.h"
#include "ps/core/node_info.h"
#include "ps/constants.h"

namespace mindspore {
namespace ps {
namespace core {
// CommunicatorBase is used to receive request and send response for server.
// It is the base class of HttpCommunicator and TcpCommunicator.
class CommunicatorBase {
 public:
  using MessageCallBack = std::function<void(std::shared_ptr<MessageHandler>)>;
  using HttpMsgCallBack = std::function<void(std::shared_ptr<HttpMessageHandler>)>;
  using OnNodeEventCallback = std::function<void(const NodeEvent &)>;
  using TcpMsgCallBack = std::function<void(std::shared_ptr<core::TcpConnection> conn,
                                            std::shared_ptr<core::MessageMeta> meta, DataPtr data, size_t size)>;
  using CertainEventCallBack = std::function<void(void)>;
  CommunicatorBase() = default;
  virtual ~CommunicatorBase() = default;
  virtual bool Init(const std::string &ip, std::int16_t port) = 0;
  virtual bool Start() = 0;
  virtual bool Stop() = 0;
  virtual void RegisterMsgCallBack(const std::string &msg_type, const MessageCallBack &cb) = 0;

  bool SendResponse(const void *rsp_data, size_t rsp_len, std::shared_ptr<MessageHandler> msg_handler);

  // This method should be called to block server's main thread.
  void WaitUntilCommStop();

 protected:
  std::unordered_map<std::string, MessageCallBack> msg_callbacks_;
  std::thread running_thread_;
};
}  // namespace core
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_CORE_COMMUNICATOR_COMMUNICATOR_BASE_H_

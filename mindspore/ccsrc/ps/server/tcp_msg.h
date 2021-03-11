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

#ifndef MINDSPORE_CCSRC_PS_SERVER_TCP_MSG_H_
#define MINDSPORE_CCSRC_PS_SERVER_TCP_MSG_H_

#include "proto/ps.pb.h"
#include "ps/common/common.h"
#include "ps/core/server_node.h"
#include "ps/server/message.h"

namespace mindspore {
namespace ps {
class TcpMsg : public Message {
 public:
  TcpMsg(std::shared_ptr<ServerNode> server_node, std::shared_ptr<TcpConnection> conn,
         std::shared_ptr<MessageMeta> meta, DataPtr data, size_t size);
  ~TcpMsg() override = default;
  unsigned char *data() const;
  size_t len() const;
  void TcpRespond(unsigned char *data, size_t len);

 private:
  std::shared_ptr<ServerNode> server_node_;
  std::shared_ptr<TcpConnection> tcp_conn_;
  // MessageMeta is used for server to get the user command and to find communication peer when responding.
  std::shared_ptr<MessageMeta> meta_;
  // We use data of shared_ptr array so that the raw pointer won't be released until the reference is 0.
  DataPtr data_ptr_;
  void *data_;
  size_t len_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_TCP_MSG_H_
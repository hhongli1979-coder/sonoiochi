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

#ifndef MINDSPORE_CCSRC_PS_SERVER_INTERNAL_COMM_H_
#define MINDSPORE_CCSRC_PS_SERVER_INTERNAL_COMM_H_

#include <memory>
#include "ps/common/common.h"
#include "ps/server/tcp_communicator.h"

namespace mindspore {
namespace ps {
class InternalComm {
 public:
  InternalComm() = default;
  virtual ~InternalComm() = default;
  void Init(std::shared_ptr<TcpCommunicator> comm);
  uint32_t local_rank();

 protected:
  virtual void RegisterMsgCallBack() { return; }

  std::shared_ptr<TcpCommunicator> comm_;
  std::shared_ptr<core::ServerNode> server_node_;
  uint32_t local_rank_;
  uint32_t server_num_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // #ifndef MINDSPORE_CCSRC_PS_SERVER_INTERNAL_COMM_H_

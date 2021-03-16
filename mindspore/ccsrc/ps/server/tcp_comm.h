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

#ifndef MINDSPORE_CCSRC_PS_SERVER_TCP_COMM_H_
#define MINDSPORE_CCSRC_PS_SERVER_TCP_COMM_H_

#include <map>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include "proto/ps.pb.h"
#include "ps/ps_context.h"
#include "ps/core/cluster_metadata.h"
#include "ps/core/server_node.h"
#include "ps/server/communicator.h"

namespace mindspore {
namespace ps {
const std::unordered_map<CommandCode, std::string> kTcpCmdToName = {
  {CommandCode::PUSH, "push"},
  {CommandCode::PULL, "pull"},
  {CommandCode::REPORT_CNT, "reportCount"},
  {CommandCode::QUERY_CNT_ENOUGH, "queryCntEnough"},
  {CommandCode::RESET_CNT, "resetCnt"},
  {CommandCode::GET_VALUE, "getValue"},
  {CommandCode::PUT_VALUE, "putValue"},
  {CommandCode::COUNTER_EVENT, "counterEvent"},
};

class TcpComm : public Communicator {
 public:
  explicit TcpComm(const std::shared_ptr<ThreadPool> &thread_pool)
      : Communicator(thread_pool),
        running_(false),
        server_num_(0),
        worker_num_(0),
        scheduler_ip_(""),
        scheduler_port_(0) {}
  ~TcpComm() = default;
  void Init(const std::string &ip = "0.0.0.0", std::int16_t port = 0) override;
  void Start() override;
  void Stop() override;
  void SetMsgHandler(const std::string &name, MsgHandler handler) override;
  void Respond(unsigned char *rsp_data, size_t rsp_len, std::shared_ptr<Message> req_msg) override;

  void RegisterEventCallBack(const NodeEvent &event, const CertainEventCallBack &event_cb);
  std::shared_ptr<ServerNode> server_node();
  template <class T>
  bool SendPbRequest(const T &pb_msg, const uint32_t &rank_id, int command,
                     std::shared_ptr<std::vector<unsigned char>> *output = nullptr) {
    const std::string &msg_str = pb_msg.SerializeAsString();
    std::shared_ptr<unsigned char[]> msg(new unsigned char[msg_str.size()]);
    memcpy_s(msg.get(), msg_str.size(), msg_str.c_str(), msg_str.size());
    if (output != nullptr) {
      if (!server_node_->Send(NodeRole::SERVER, rank_id, msg, msg_str.size(), command, output)) {
        MS_LOG(ERROR) << "Query leader server whether count is enough failed.";
        return false;
      }
    } else {
      if (!server_node_->Send(NodeRole::SERVER, rank_id, msg, msg_str.size(), command)) {
        MS_LOG(ERROR) << "Query leader server whether count is enough failed.";
        return false;
      }
    }
    return true;
  }

 private:
  ServerTcpMsgHandlerFunc tcp_msg_handler_;
  OnNodeEventCallback event_callback_;
  std::map<NodeEvent, CertainEventCallBack> certain_event_to_callback_;
  bool running_;
  uint32_t server_num_;
  uint32_t worker_num_;
  std::string scheduler_ip_;
  uint16_t scheduler_port_;
  std::shared_ptr<ServerNode> server_node_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_TCP_COMM_H_

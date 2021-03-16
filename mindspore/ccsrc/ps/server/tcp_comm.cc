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

#include <string>
#include <memory>
#include <thread>
#include "proto/ps.pb.h"
#include "proto/comm.pb.h"
#include "ps/server/tcp_comm.h"
#include "ps/server/tcp_msg.h"

namespace mindspore {
namespace ps {
void TcpComm::Init(const std::string &, std::int16_t) {
  worker_num_ = PSContext::instance()->worker_num();
  server_num_ = PSContext::instance()->server_num();
  scheduler_ip_ = PSContext::instance()->scheduler_ip();
  scheduler_port_ = PSContext::instance()->scheduler_port();
  ClusterMetadata::instance()->Init(worker_num_, server_num_, scheduler_ip_, scheduler_port_);
  MS_LOG(INFO) << "Initialize cluster config for server. Worker number:" << worker_num_
               << ", Server number:" << server_num_ << ", Scheduler ip:" << scheduler_ip_
               << ", Scheduler port:" << scheduler_port_;
  server_node_ = std::make_shared<ServerNode>();
  return;
}

void TcpComm::Start() {
  if (running_) {
    MS_LOG(INFO) << "The TCP communicator has already started.";
    return;
  }
  MS_EXCEPTION_IF_NULL(server_node_);

  // Set message callback. For example, message of push/pull, etc.
  tcp_msg_handler_ = std::bind(
    [&](std::shared_ptr<TcpConnection> conn, std::shared_ptr<MessageMeta> meta, std::shared_ptr<unsigned char[]> data,
        size_t size) -> void {
      CommandCode user_command = static_cast<CommandCode>(meta->user_cmd());
      const std::string &name = kTcpCmdToName.at(user_command);
      if (name == "" || !msg_handlers_[name]) {
        MS_LOG(ERROR) << "Tcp server doesn't support command " << user_command;
        return;
      }

      MS_LOG(DEBUG) << "Receive message for business " << name;
      std::shared_ptr<Message> msg = std::make_shared<TcpMsg>(server_node_, conn, meta, data, size);
      thread_pool_->Submit(msg_handlers_[name], msg);
      return;
    },
    std::placeholders::_1, std::placeholders::_2, std::placeholders::_3, std::placeholders::_4);
  server_node_->set_handler(tcp_msg_handler_);

  // Set event callback. For example, event of scaling out/int event, etc.
  event_callback_ = std::bind(
    [&](const NodeEvent &event) -> void {
      MS_LOG(INFO) << "Server receives event " << event;
      certain_event_to_callback_[event]();
    },
    std::placeholders::_1);
  server_node_->set_event_callback(event_callback_);

  server_node_->Start();
  running_ = true;
  running_thread_ = std::thread([&]() {
    while (running_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
  return;
}

void TcpComm::Stop() {
  MS_EXCEPTION_IF_NULL(server_node_);
  server_node_->Finish();
  server_node_->Stop();
  running_ = false;
  return;
}

void TcpComm::SetMsgHandler(const std::string &name, MsgHandler handler) {
  if (msg_handlers_.count(name) != 0) {
    MS_LOG(ERROR) << "Tcp message handler for " << name << " is set.";
    return;
  }
  msg_handlers_[name] = handler;
  return;
}

void TcpComm::RegisterEventCallBack(const NodeEvent &event, const CertainEventCallBack &event_cb) {
  certain_event_to_callback_.try_emplace(event, event_cb);
}

void TcpComm::Respond(unsigned char *rsp_data, size_t rsp_len, std::shared_ptr<Message> req_msg) {
  if (rsp_data == nullptr || req_msg == nullptr) {
    MS_LOG(ERROR) << "Tcp responding input invalid.";
    return;
  }
  auto tcp_msg = std::dynamic_pointer_cast<TcpMsg>(req_msg);
  if (tcp_msg == nullptr) {
    MS_LOG(ERROR) << "tcp_msg is not a class of TcpMsg. Tcp responding failed.";
    return;
  }
  tcp_msg->TcpRespond(rsp_data, rsp_len);
  return;
}

std::shared_ptr<ServerNode> TcpComm::server_node() { return server_node_; }
}  // namespace ps
}  // namespace mindspore

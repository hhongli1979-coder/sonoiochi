/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "distributed/rpc/tcp/tcp_client.h"

namespace mindspore {
namespace distributed {
namespace rpc {
bool TCPClient::Initialize() {
  bool rt = false;
  if (tcp_comm_ == nullptr) {
    tcp_comm_ = std::make_unique<TCPComm>();
    MS_EXCEPTION_IF_NULL(tcp_comm_);

    // This message handler is used to accept and maintain the received message from the tcp server.
    tcp_comm_->SetMessageHandler([this](MessageBase *const message) -> MessageBase *const {
      // Wait for the previous received message has been handled.
      MS_LOG(ERROR) << "---------- 2.0 received message: " << message->body;
      std::unique_lock<std::mutex> lock(mutex_);
      MS_LOG(ERROR) << "---------- 2.1 received message: " << message->body;

      // Nofity the sender according to the message sending order.
      auto cond_var = busy_cond_vars_.front();
      busy_cond_vars_.pop();
      MS_EXCEPTION_IF_NULL(cond_var);

      messages_[cond_var] = message;

      cond_var->notify_one();
      middle_cond_vars_.push(cond_var);

      MS_LOG(ERROR) << "---------- 2.2 received message: " << message->body << " cond: " << cond_var;
      return NULL_MSG;
    });
    rt = tcp_comm_->Initialize();
  } else {
    rt = true;
  }

  const size_t capacity = 10;
  for (size_t i = 0; i < capacity; ++i) {
    auto cond_var = std::make_shared<std::condition_variable>();
    idle_cond_vars_.push(cond_var);
  }
  return rt;
}

void TCPClient::Finalize() {
  if (tcp_comm_ != nullptr) {
    tcp_comm_->Finalize();
    tcp_comm_.reset();
    tcp_comm_ = nullptr;
  }
}

bool TCPClient::Connect(const std::string &dst_url, size_t retry_count) {
  size_t interval = 5;
  for (size_t i = 0; i < retry_count; ++i) {
    if (tcp_comm_->Connect(dst_url)) {
      MS_LOG(INFO) << "Connected to the tcp server " << dst_url << " successfully.";
      return true;
    } else {
      MS_LOG(WARNING) << "Failed to connect to the tcp server : " << dst_url << ", retry to reconnect(" << (i + 1)
                      << "/" << retry_count << ")...";
      tcp_comm_->Disconnect(dst_url);
      sleep(interval);
    }
  }
  return false;
}

bool TCPClient::IsConnected(const std::string &dst_url) { return tcp_comm_->IsConnected(dst_url); }

bool TCPClient::Disconnect(const std::string &dst_url, size_t timeout_in_sec) {
  bool rt = false;
  tcp_comm_->Disconnect(dst_url);

  size_t timeout_in_ms = timeout_in_sec * 1000;
  size_t sleep_in_ms = 100;
  useconds_t sleep_in_us = 100000;

  while (true) {
    if (!tcp_comm_->IsConnected(dst_url)) {
      rt = true;
      break;
    }
    if (timeout_in_ms > sleep_in_ms) {
      timeout_in_ms -= sleep_in_ms;
    } else {
      break;
    }
    (void)usleep(sleep_in_us);
  }
  return rt;
}

int TCPClient::SendSync(std::unique_ptr<MessageBase> &&msg) { return tcp_comm_->Send(msg.release(), true); }

void TCPClient::SendAsync(std::unique_ptr<MessageBase> &&msg) { (void)tcp_comm_->Send(msg.release(), false); }

MessageBase *TCPClient::ReceiveSync(std::unique_ptr<MessageBase> &&msg, uint32_t timeout) {
  std::unique_lock<std::mutex> lock(mutex_);
  MessageBase *message = nullptr;
  MS_LOG(ERROR) << "---------- 1. send message: " << msg->body;

  if (idle_cond_vars_.size() == 0) {
    return NULL_MSG;
  }
  MS_LOG(ERROR) << "--------------------- idle size: " << idle_cond_vars_.size() << " busy: " << busy_cond_vars_.size() << " middle: " << middle_cond_vars_.size();
  auto cond_var = idle_cond_vars_.front(); 
  idle_cond_vars_.pop();
  busy_cond_vars_.push(cond_var);
  MS_LOG(ERROR) << "--------------------- idle size: " << idle_cond_vars_.size() << " busy: " << busy_cond_vars_.size() << " middle: " << middle_cond_vars_.size() << " cond: " << cond_var;

  int retval = tcp_comm_->Send(msg.release(), true);
  if (retval > 0) {
    bool res =
      cond_var->wait_for(lock, std::chrono::seconds(timeout), [this, &cond_var] { return messages_[cond_var] != nullptr; });
    MS_LOG(ERROR) << "---------- 3.0 handle message: " << messages_[cond_var]->body << " cond: " << cond_var;
    if (res) {
      MS_LOG(ERROR) << "---------- 3.1 handle message: " << messages_[cond_var]->body << " cond: " << cond_var;
      // Clear the address of received message before returning this address to the caller, because the next
      // `ReceiveSync` call will block on the received message's condition variable.
      message = messages_[cond_var];
      messages_[cond_var] = nullptr;
      MS_LOG(ERROR) << "---------- 3.2 handle message: " << message->body << " cond: " << cond_var;
    }
  }
  auto middle_cond_var = middle_cond_vars_.front();
  middle_cond_vars_.pop();
  idle_cond_vars_.push(middle_cond_var);
  MS_LOG(ERROR) << "+++++++++++++++++++++ idle size: " << idle_cond_vars_.size() << " busy: " << busy_cond_vars_.size() << " middle: " << middle_cond_vars_.size() << " cond: " << middle_cond_var << " " << cond_var;

  return message;
}

bool TCPClient::Flush(const std::string &dst_url) { return tcp_comm_->Flush(dst_url); }
}  // namespace rpc
}  // namespace distributed
}  // namespace mindspore

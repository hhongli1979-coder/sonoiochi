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

#include "distributed/rpc/tcp/tcp_server.h"

namespace mindspore {
namespace distributed {
namespace rpc {
bool TCPServer::Initialize(const std::string &url, const MemAllocateCallback &allocate_cb) {
  return InitializeImpl(url, allocate_cb);
}

bool TCPServer::Initialize(const MemAllocateCallback &allocate_cb) { return InitializeImpl("", allocate_cb); }

void TCPServer::Finalize() {
  if (tcp_comm_ != nullptr) {
    tcp_comm_->Finalize();
    tcp_comm_.reset();
    tcp_comm_ = nullptr;
  }
}

void TCPServer::SetMessageHandler(const MessageHandler &handler) { tcp_comm_->SetMessageHandler(handler); }

std::string TCPServer::GetIP() const { return ip_; }

uint32_t TCPServer::GetPort() const { return port_; }

bool TCPServer::InitializeImpl(const std::string &url, const MemAllocateCallback &allocate_cb) {
  if (tcp_comm_ == nullptr) {
    tcp_comm_ = std::make_unique<TCPComm>(enable_ssl_);
    MS_EXCEPTION_IF_NULL(tcp_comm_);
    bool rt = tcp_comm_->Initialize();
    if (!rt) {
      MS_LOG(EXCEPTION) << "Failed to initialize tcp comm";
    }

    int result;
    if (url != "") {
      result = tcp_comm_->StartServerSocket(url, allocate_cb);
      ip_ = SocketOperation::GetIP(url);
    } else {
      auto current_port = port_range_.first;
      do {
        std::string new_url;
        if (port_range_.first > port_range_.second) {
          MS_LOG(EXCEPTION) << "The port range " << port_range_.first << " to " << port_range_.second << " is invalid.";
        }
        new_url = SocketOperation::GetLocalIP() + ":" + std::to_string(current_port);
        result = tcp_comm_->StartServerSocket(new_url, allocate_cb);
        if (result == -2) {
          current_port++;
          MS_LOG(WARNING) << "The address " << new_url
                          << " is in use. Select another url. Port increases: " << current_port;
          if (current_port > port_range_.second) {
            MS_LOG(EXCEPTION) << "Port range " << port_range_.first << " to " << port_range_.second
                              << " are all occupied already.";
          }
        } else if (result == -1) {
          rt = false;
          break;
        } else {
          rt = true;
          break;
        }
      } while (result != 0);
      ip_ = SocketOperation::GetLocalIP();
    }

    auto server_fd = tcp_comm_->GetServerFd();
    port_ = SocketOperation::GetPort(server_fd);

    return rt;
  } else {
    return true;
  }
}
}  // namespace rpc
}  // namespace distributed
}  // namespace mindspore

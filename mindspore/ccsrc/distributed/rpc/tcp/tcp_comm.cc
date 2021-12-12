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

#include <mutex>

#include "actor/aid.h"
#include "actor/msg.h"
#include "distributed/rpc/tcp/constants.h"
#include "distributed/rpc/tcp/tcp_socket_operation.h"
#include "distributed/rpc/tcp/connection_pool.h"

#include "distributed/rpc/tcp/tcp_comm.h"

namespace mindspore {
namespace distributed {
namespace rpc {
constexpr auto MAX_RECV_COUNT = 3;
std::string TCPComm::advertise_url_ = "";
bool TCPComm::is_http_msg_ = false;
uint64_t TCPComm::output_buf_size_ = 0;
IOMgr::MessageHandler TCPComm::message_handler_;

int DoConnect(const std::string &to, Connection *conn, ConnectionCallBack event_callback,
              ConnectionCallBack write_callback, ConnectionCallBack read_callback) {
  SocketAddress addr;
  if (!SocketOperation::GetSockAddr(to, addr)) {
    return -1;
  }
  int sock_fd = SocketOperation::CreateServerSocket(addr.sa.sa_family);
  if (sock_fd < 0) {
    return -1;
  }

  conn->socket_fd = sock_fd;
  conn->event_callback = event_callback;
  conn->write_callback = write_callback;
  conn->read_callback = read_callback;

  int ret = TCPComm::Connect(conn, (struct sockaddr *)&addr, sizeof(addr));
  if (ret < 0) {
    close(sock_fd);
    conn->socket_fd = -1;
    return -1;
  }
  return 0;
}

void DoDisconnect(int fd, Connection *conn, uint32_t error, int soError) {
  if (LOG_CHECK_EVERY_N()) {
    MS_LOG(INFO) << "connect fail, fd:" << fd << ",to:" << conn->destination.c_str() << ",events:" << error
                 << ",errno:" << soError;
  }

  conn->state = ConnectionState::DISCONNECTING;
  conn->error_code = soError;
  conn->event_callback(conn);
  return;
}

void ConnectedEventHandler(int fd, uint32_t events, void *context) {
  uint32_t error = events & (EPOLLERR | EPOLLHUP | EPOLLRDHUP);
  int soError = 0;
  Connection *conn = reinterpret_cast<Connection *>(context);
  conn->socket_operation->ConnEstablishedEventHandler(fd, events, context);
  if (conn->state == ConnectionState::DISCONNECTING) {
    DoDisconnect(fd, conn, error, soError);
    return;
  } else if (conn->state != ConnectionState::CONNECTED) {
    return;
  }

  if (!conn->ReconnectSourceSocket(fd, events, &soError, error)) {
    DoDisconnect(fd, conn, error, soError);
    return;
  }
  if (conn->write_callback) {
    conn->write_callback(conn);
  }
  return;
}

void OnAccept(int server, uint32_t events, void *arg) {
  if (events & (EPOLLHUP | EPOLLERR)) {
    MS_LOG(ERROR) << "error event serverfd:" << server << ",events:" << events;
    return;
  }
  TCPComm *tcpmgr = reinterpret_cast<TCPComm *>(arg);
  if (tcpmgr->recv_event_loop_ == nullptr) {
    MS_LOG(ERROR) << "EventLoop is null serverfd:" << server << ",events:" << events;
    return;
  }

  // accept connection
  auto acceptFd = SocketOperation::Accept(server);
  if (acceptFd < 0) {
    MS_LOG(ERROR) << "accept fail serverfd:" << server << ",events:" << events;
    return;
  }

  Connection *conn = new (std::nothrow) Connection();
  if (conn == nullptr) {
    MS_LOG(ERROR) << "new Connection fail serverfd:" << server << ",events:" << events << ",acceptFd:" << acceptFd;
    close(acceptFd);
    acceptFd = -1;
    return;
  }

  // init metrics
  conn->send_metrics = new (std::nothrow) SendMetrics();
  if (conn->send_metrics == nullptr) {
    MS_LOG(ERROR) << "new Connection fail serverfd:" << server << ",events:" << events << ",acceptFd:" << acceptFd;
    close(acceptFd);
    acceptFd = -1;
    delete conn;
    return;
  }

  conn->socket_fd = acceptFd;
  conn->source = TCPComm::advertise_url_;
  conn->peer = SocketOperation::GetPeer(acceptFd);

  conn->is_remote = true;
  conn->recv_event_loop = tcpmgr->recv_event_loop_;
  conn->send_event_loop = tcpmgr->send_event_loop_;

  conn->event_callback = TCPComm::EventCallBack;
  conn->write_callback = TCPComm::WriteCallBack;
  conn->read_callback = TCPComm::ReadCallBack;

  int retval = conn->Initialize();
  if (retval != BUS_OK) {
    MS_LOG(ERROR) << "add acceptFd event fail serverfd:" << server << ",events:" << events << ",acceptFd:" << acceptFd;
    close(acceptFd);
    acceptFd = -1;
    delete conn->send_metrics;
    delete conn;
    return;
  }
}

void DoSend(Connection *conn) {
  while (!conn->send_message_queue.empty() || conn->total_send_len != 0) {
    if (conn->total_send_len == 0) {
      conn->FillSendMessage(conn->send_message_queue.front(), TCPComm::advertise_url_, TCPComm::IsHttpMsg());
      conn->send_message_queue.pop();
    }

    int sendLen = conn->socket_operation->SendMessage(conn, &conn->send_kernel_msg, conn->total_send_len);
    if (sendLen > 0) {
      if (conn->total_send_len == 0) {
        // update metrics
        conn->send_metrics->UpdateError(false);

        TCPComm::output_buf_size_ -= conn->send_message->body.size();
        conn->output_buffer_size -= conn->send_message->body.size();
        delete conn->send_message;
        conn->send_message = nullptr;
      }

    } else if (sendLen == 0) {
      // EAGAIN
      (void)conn->recv_event_loop->UpdateEpollEvent(conn->socket_fd, EPOLLOUT | EPOLLIN | EPOLLHUP | EPOLLERR);
      break;

    } else {
      // update metrics
      conn->send_metrics->UpdateError(true, conn->error_code);
      conn->state = ConnectionState::DISCONNECTING;
      break;
    }
  }
}

TCPComm::~TCPComm() {
  try {
    Finalize();
  } catch (...) {
  }
}

void TCPComm::SendExitMsg(const std::string &from, const std::string &to) {
  if (message_handler_ != nullptr) {
    std::unique_ptr<MessageBase> exitMsg(new (std::nothrow) MessageBase(MessageBase::Type::KEXIT));
    BUS_OOM_EXIT(exitMsg);

    exitMsg->SetFrom(AID(from));
    exitMsg->SetTo(AID(to));

    message_handler_(std::move(exitMsg));
  }
}

void TCPComm::SetMessageHandler(IOMgr::MessageHandler handler) { message_handler_ = handler; }

bool TCPComm::Initialize() {
  if (ConnectionPool::GetConnectionPool() == nullptr) {
    MS_LOG(ERROR) << "new ConnectionPool failed";
    return false;
  }
  recv_event_loop_ = new (std::nothrow) EventLoop();
  if (recv_event_loop_ == nullptr) {
    MS_LOG(ERROR) << "new recv evLoop failed";
    return false;
  }

  bool ok = recv_event_loop_->Initialize(TCP_RECV_EVLOOP_THREADNAME);
  if (!ok) {
    MS_LOG(ERROR) << "recv evLoop init failed";
    delete recv_event_loop_;
    recv_event_loop_ = nullptr;
    return false;
  }

  send_event_loop_ = new (std::nothrow) EventLoop();
  if (send_event_loop_ == nullptr) {
    MS_LOG(ERROR) << "new send evLoop failed";
    delete recv_event_loop_;
    recv_event_loop_ = nullptr;
    return false;
  }
  ok = send_event_loop_->Initialize(TCP_SEND_EVLOOP_THREADNAME);
  if (!ok) {
    MS_LOG(ERROR) << "send evLoop init failed";
    delete recv_event_loop_;
    recv_event_loop_ = nullptr;
    delete send_event_loop_;
    send_event_loop_ = nullptr;
    return false;
  }

  if (g_httpKmsgEnable < 0) {
    char *httpKmsgEnv = getenv("LITEBUS_HTTPKMSG_ENABLED");
    if (httpKmsgEnv != nullptr) {
      if (std::string(httpKmsgEnv) == "true" || std::string(httpKmsgEnv) == "1") {
        is_http_msg_ = true;
      }
    }
  } else {
    is_http_msg_ = (g_httpKmsgEnable == 0) ? false : true;
  }

  ConnectionPool::GetConnectionPool()->SetLinkPattern(is_http_msg_);
  return true;
}

bool TCPComm::StartServerSocket(const std::string &url, const std::string &aAdvertiseUrl) {
  server_fd_ = SocketOperation::Listen(url);
  if (server_fd_ < 0) {
    MS_LOG(ERROR) << "listen fail, url:" << url.c_str() << ",advertise_url_:" << advertise_url_.c_str();
    return false;
  }

  url_ = url;
  advertise_url_ = aAdvertiseUrl;

  if (advertise_url_.empty()) {
    advertise_url_ = url_;
  }

  size_t index = url.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index != std::string::npos) {
    url_ = url.substr(index + strlen(URL_PROTOCOL_IP_SEPARATOR));
  }

  index = advertise_url_.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index != std::string::npos) {
    advertise_url_ = advertise_url_.substr(index + strlen(URL_PROTOCOL_IP_SEPARATOR));
  }

  // Register read event callback for server socket
  int retval = recv_event_loop_->SetEventHandler(server_fd_, EPOLLIN | EPOLLHUP | EPOLLERR, OnAccept,
                                                 reinterpret_cast<void *>(this));
  if (retval != BUS_OK) {
    MS_LOG(ERROR) << "add server event fail, url:" << url.c_str() << ",advertise_url_:" << advertise_url_.c_str();
    return false;
  }
  MS_LOG(INFO) << "start server succ fd:" << server_fd_ << ",url:" << url.c_str()
               << ",advertise_url_:" << advertise_url_.c_str();
  return true;
}

void TCPComm::ReadCallBack(void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);
  int count = 0;
  int retval = 0;
  do {
    retval = ReceiveMessage(conn);
    ++count;
  } while (retval > 0 && count < MAX_RECV_COUNT);

  return;
}

void TCPComm::EventCallBack(void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);

  if (conn->state == ConnectionState::CONNECTED) {
    Connection::conn_mutex.lock();
    DoSend(conn);
    Connection::conn_mutex.unlock();

  } else if (conn->state == ConnectionState::DISCONNECTING) {
    Connection::conn_mutex.lock();
    output_buf_size_ -= conn->output_buffer_size;
    ConnectionPool::GetConnectionPool()->CloseConnection(conn);
    Connection::conn_mutex.unlock();
  }
}

void TCPComm::WriteCallBack(void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);
  if (conn->state == ConnectionState::CONNECTED) {
    Connection::conn_mutex.lock();
    DoSend(conn);
    Connection::conn_mutex.unlock();
  }
}

int TCPComm::ReceiveMessage(Connection *conn) {
  conn->CheckMessageType();
  switch (conn->recv_message_type) {
    case ParseType::KMSG:
      return conn->ReceiveMessage(message_handler_);

#ifdef HTTP_ENABLED
    case ParseType::KHTTP_REQ:
      if (httpReqCb) {
        return httpReqCb(conn, message_handler_);
      } else {
        conn->state = ConnectionState::DISCONNECTING;
        return -1;
      }

    case ParseType::KHTTP_RSP:
      if (httpRspCb) {
        return httpRspCb(conn, message_handler_);
      } else {
        conn->state = ConnectionState::DISCONNECTING;
        return -1;
      }
#endif

    default:
      return 0;
  }
}

int TCPComm::SetConnectedHandler(Connection *conn) {
  /* add to epoll */
  return conn->recv_event_loop->SetEventHandler(conn->socket_fd,
                                                (uint32_t)(EPOLLOUT | EPOLLHUP | EPOLLRDHUP | EPOLLERR),
                                                ConnectedEventHandler, reinterpret_cast<void *>(conn));
}

int TCPComm::Connect(Connection *conn, const struct sockaddr *sa, socklen_t saLen) {
  int retval = 0;
  uint16_t localPort = -1;

  retval = SocketOperation::Connect(conn->socket_fd, sa, saLen, localPort);
  if (retval != BUS_OK) {
    return BUS_ERROR;
  }

  // Init connection metrics.
  if (conn->send_metrics == nullptr) {
    conn->send_metrics = new (std::nothrow) SendMetrics();
    if (conn->send_metrics == nullptr) {
      return BUS_ERROR;
    }
  }

  // Add the socket of this connection to epoll.
  retval = SetConnectedHandler(conn);

  if (retval != BUS_OK) {
    if (conn->send_metrics != nullptr) {
      delete conn->send_metrics;
      conn->send_metrics = nullptr;
    }
    return BUS_ERROR;
  }
  return BUS_OK;
}

void TCPComm::Send(MessageBase *msg, const TCPComm *tcpmgr, bool remoteLink, bool isExactNotRemote) {
  std::lock_guard<std::mutex> lock(Connection::conn_mutex);
  Connection *conn = ConnectionPool::GetConnectionPool()->FindConnection(msg->to.Url(), remoteLink, isExactNotRemote);

  // Create a new connection if the connection to target of the message does not existed.
  if (conn == nullptr) {
    if (remoteLink && (!isExactNotRemote)) {
      MS_LOG(ERROR) << "send,not found remote link and send fail name:" << msg->name.c_str()
                    << ",from:" << advertise_url_.c_str() << ",to:" << msg->to.Url().c_str();
      delete msg;
      return;
    }
    conn = new (std::nothrow) Connection();
    if (conn == nullptr) {
      MS_LOG(ERROR) << "send,new Connection fail and send fail name:" << msg->name.c_str()
                    << ",from:" << advertise_url_.c_str() << ",to:" << msg->to.Url().c_str();
      delete msg;
      return;
    }
    conn->source = advertise_url_;
    conn->destination = msg->to.Url();
    conn->recv_event_loop = tcpmgr->recv_event_loop_;
    conn->send_event_loop = tcpmgr->send_event_loop_;
    conn->InitSocketOperation();

    int ret = DoConnect(msg->to.Url(), conn, TCPComm::EventCallBack, TCPComm::WriteCallBack, TCPComm::ReadCallBack);
    if (ret < 0) {
      MS_LOG(ERROR) << "send,connection fail and send fail name:" << msg->name.c_str()
                    << ",from:" << advertise_url_.c_str() << ",to:" << msg->to.Url().c_str();
      if (conn->socket_operation != nullptr) {
        delete conn->socket_operation;
        conn->socket_operation = nullptr;
      }
      delete conn;
      delete msg;
      return;
    }
    ConnectionPool::GetConnectionPool()->AddConnection(conn);
  }

  if (!conn->is_remote && !isExactNotRemote && conn->priority == ConnectionPriority::PRI_LOW) {
    Connection *remoteConn = ConnectionPool::GetConnectionPool()->ExactFindConnection(msg->to.Url(), true);
    if (remoteConn != nullptr && remoteConn->state == ConnectionState::CONNECTED) {
      conn = remoteConn;
    }
  }

  // Prepare the message.
  if (conn->total_send_len == 0) {
    conn->FillSendMessage(msg, advertise_url_, is_http_msg_);
  } else {
    conn->send_message_queue.emplace(msg);
  }

  // Send the message.
  if (conn->state == ConnectionState::CONNECTED) {
    DoSend(conn);
  }
}

void TCPComm::SendByRecvLoop(MessageBase *msg, const TCPComm *tcpmgr, bool remoteLink, bool isExactNotRemote) {
  recv_event_loop_->AddTask(
    [msg, tcpmgr, remoteLink, isExactNotRemote] { TCPComm::Send(msg, tcpmgr, remoteLink, isExactNotRemote); });
}

int TCPComm::Send(MessageBase *msg, bool remoteLink, bool isExactNotRemote) {
  return send_event_loop_->AddTask([msg, this, remoteLink, isExactNotRemote] {
    std::lock_guard<std::mutex> lock(Connection::conn_mutex);
    // Search connection by the target address
    bool exactNotRemote = is_http_msg_ || isExactNotRemote;
    Connection *conn = ConnectionPool::GetConnectionPool()->FindConnection(msg->to.Url(), remoteLink, exactNotRemote);
    if (conn == nullptr) {
      if (remoteLink && (!exactNotRemote)) {
        MS_LOG(ERROR) << "send,not found remote link and send fail name:" << msg->name.c_str()
                      << ",from:" << advertise_url_.c_str() << ",to:" << msg->to.Url().c_str();
        auto *ptr = msg;
        delete ptr;
        ptr = nullptr;

        return;
      }
      this->SendByRecvLoop(msg, this, remoteLink, exactNotRemote);
      return;
    }

    if (conn->state != CONNECTED && conn->send_message_queue.size() >= SENDMSG_QUEUELEN) {
      MS_LOG(WARNING) << "msg droped name:" << msg->name.c_str() << ",fd:" << conn->socket_fd
                      << ",to:" << conn->destination.c_str() << ",remote:" << conn->is_remote;
      auto *ptr = msg;
      delete ptr;
      ptr = nullptr;

      return;
    }

    if (conn->state == ConnectionState::CLOSE || conn->state == ConnectionState::DISCONNECTING) {
      this->SendByRecvLoop(msg, this, remoteLink, exactNotRemote);
      return;
    }

    if (!conn->is_remote && !exactNotRemote && conn->priority == ConnectionPriority::PRI_LOW) {
      Connection *remoteConn = ConnectionPool::GetConnectionPool()->ExactFindConnection(msg->to.Url(), true);
      if (remoteConn != nullptr && remoteConn->state == ConnectionState::CONNECTED) {
        conn = remoteConn;
      }
    }

    output_buf_size_ += msg->body.size();
    if (conn->total_send_len == 0) {
      conn->FillSendMessage(msg, advertise_url_, is_http_msg_);
    } else {
      conn->send_message_queue.emplace(msg);
    }

    if (conn->state == ConnectionState::CONNECTED) {
      DoSend(conn);
    }
  });
}

void TCPComm::CollectMetrics() {
  send_event_loop_->AddTask([this] {
    Connection::conn_mutex.lock();
    Connection *maxConn = ConnectionPool::GetConnectionPool()->FindMaxConnection();
    Connection *fastConn = ConnectionPool::GetConnectionPool()->FindFastConnection();

    if (message_handler_ != nullptr) {
      IntTypeMetrics intMetrics;
      StringTypeMetrics stringMetrics;

      if (maxConn != nullptr) {
        intMetrics.push(maxConn->socket_fd);
        intMetrics.push(maxConn->error_code);
        intMetrics.push(maxConn->send_metrics->accum_msg_count);
        intMetrics.push(maxConn->send_metrics->max_msg_size);
        stringMetrics.push(maxConn->destination);
        stringMetrics.push(maxConn->send_metrics->last_succ_msg_name);
        stringMetrics.push(maxConn->send_metrics->last_fail_msg_name);
      }
      if (fastConn != nullptr && fastConn->IsSame(maxConn)) {
        intMetrics.push(fastConn->socket_fd);
        intMetrics.push(fastConn->error_code);
        intMetrics.push(fastConn->send_metrics->accum_msg_count);
        intMetrics.push(fastConn->send_metrics->max_msg_size);
        stringMetrics.push(fastConn->destination);
        stringMetrics.push(fastConn->send_metrics->last_succ_msg_name);
        stringMetrics.push(fastConn->send_metrics->last_fail_msg_name);
      }
    }

    ConnectionPool::GetConnectionPool()->ResetAllConnMetrics();
    Connection::conn_mutex.unlock();
  });
}

int TCPComm::Send(std::unique_ptr<MessageBase> &&msg, bool remoteLink, bool isExactNotRemote) {
  return Send(msg.release(), remoteLink, isExactNotRemote);
}

void TCPComm::Link(const AID &source, const AID &destination) {
  recv_event_loop_->AddTask([source, destination, this] {
    std::string to = destination.Url();
    std::lock_guard<std::mutex> lock(Connection::conn_mutex);

    // Search connection by the target address
    Connection *conn = ConnectionPool::GetConnectionPool()->FindConnection(to, false, is_http_msg_);

    if (conn == nullptr) {
      MS_LOG(INFO) << "not found link source:" << std::string(source).c_str()
                   << ",destination:" << std::string(destination).c_str();
      conn = new (std::nothrow) Connection();
      if (conn == nullptr) {
        MS_LOG(ERROR) << "new Connection fail and link fail source:" << std::string(source).c_str()
                      << ",destination:" << std::string(destination).c_str();
        SendExitMsg(source, destination);
        return;
      }
      conn->source = advertise_url_;
      conn->destination = to;

      conn->recv_event_loop = this->recv_event_loop_;
      conn->send_event_loop = this->send_event_loop_;
      conn->InitSocketOperation();

      int ret = DoConnect(to, conn, TCPComm::EventCallBack, TCPComm::WriteCallBack, TCPComm::ReadCallBack);
      if (ret < 0) {
        MS_LOG(ERROR) << "connection fail and link fail source:" << std::string(source).c_str()
                      << ",destination:" << std::string(destination).c_str();
        SendExitMsg(source, destination);
        if (conn->socket_operation != nullptr) {
          delete conn->socket_operation;
          conn->socket_operation = nullptr;
        }
        delete conn;
        return;
      }
      ConnectionPool::GetConnectionPool()->AddConnection(conn);
    }
    ConnectionPool::GetConnectionPool()->AddConnInfo(conn->socket_fd, source, destination, SendExitMsg);
    MS_LOG(INFO) << "link fd:" << conn->socket_fd << ",source:" << std::string(source).c_str()
                 << ",destination:" << std::string(destination).c_str() << ",remote:" << conn->is_remote;
  });
}

void TCPComm::UnLink(const AID &destination) {
  recv_event_loop_->AddTask([destination] {
    std::string to = destination.Url();
    std::lock_guard<std::mutex> lock(Connection::conn_mutex);
    if (is_http_msg_) {
      // When application has set 'LITEBUS_HTTPKMSG_ENABLED',it means sending-link is in links map
      // while accepting-link is differently in remoteLinks map. So we only need to delete link in exact links.
      ConnectionPool::GetConnectionPool()->ExactDeleteConnection(to, false);
    } else {
      // When application hasn't set 'LITEBUS_HTTPKMSG_ENABLED',it means sending-link and accepting-link is
      // shared
      // So we need to delete link in both links map and remote-links map.
      ConnectionPool::GetConnectionPool()->ExactDeleteConnection(to, false);
      ConnectionPool::GetConnectionPool()->ExactDeleteConnection(to, true);
    }
  });
}

void TCPComm::DoReConnectConn(Connection *conn, std::string to, const AID &source, const AID &destination, int &oldFd) {
  if (!is_http_msg_ && !conn->is_remote) {
    Connection *remoteConn = ConnectionPool::GetConnectionPool()->ExactFindConnection(to, true);
    // We will close remote link in rare cases where sending-link and accepting link coexists
    // simultaneously.
    if (remoteConn != nullptr) {
      MS_LOG(INFO) << "reconnect, close remote connect fd:" << remoteConn->socket_fd
                   << ",source:" << std::string(source).c_str() << ",destination:" << std::string(destination).c_str()
                   << ",remote:" << remoteConn->is_remote << ",state:" << remoteConn->state;
      ConnectionPool::GetConnectionPool()->CloseConnection(remoteConn);
    }
  }

  MS_LOG(INFO) << "reconnect, close old connect fd:" << conn->socket_fd << ",source:" << std::string(source).c_str()
               << ",destination:" << std::string(destination).c_str() << ",remote:" << conn->is_remote
               << ",state:" << conn->state;

  oldFd = conn->socket_fd;

  conn->recv_event_loop->DeleteEpollEvent(conn->socket_fd);
  conn->socket_operation->Close(conn);

  conn->socket_fd = -1;
  conn->recv_len = 0;

  conn->total_recv_len = 0;
  conn->recv_message_type = UNKNOWN;
  conn->state = INIT;
  if (conn->total_send_len != 0 && conn->send_message != nullptr) {
    delete conn->send_message;
  }
  conn->send_message = nullptr;
  conn->total_send_len = 0;

  if (conn->total_recv_len != 0 && conn->recv_message != nullptr) {
    delete conn->recv_message;
  }
  conn->recv_message = nullptr;
  conn->total_recv_len = 0;

  conn->recv_state = State::MSG_HEADER;
}

Connection *TCPComm::CreateDefaultConn(std::string to) {
  Connection *conn = new (std::nothrow) Connection();
  if (conn == nullptr) {
    MS_LOG(ERROR) << "new Connection fail and reconnect fail to:" << to.c_str();
    return conn;
  }
  conn->source = advertise_url_;
  conn->destination = to;
  conn->recv_event_loop = this->recv_event_loop_;
  conn->send_event_loop = this->send_event_loop_;
  conn->InitSocketOperation();
  return conn;
}

void TCPComm::Reconnect(const AID &source, const AID &destination) {
  send_event_loop_->AddTask([source, destination, this] {
    std::string to = destination.Url();
    std::lock_guard<std::mutex> lock(Connection::conn_mutex);
    Connection *conn = ConnectionPool::GetConnectionPool()->FindConnection(to, false, is_http_msg_);
    if (conn != nullptr) {
      conn->state = ConnectionState::CLOSE;
    }

    recv_event_loop_->AddTask([source, destination, this] {
      std::string to = destination.Url();
      int oldFd = -1;
      std::lock_guard<std::mutex> lock(Connection::conn_mutex);
      Connection *conn = ConnectionPool::GetConnectionPool()->FindConnection(to, false, is_http_msg_);
      if (conn != nullptr) {
        // connection already exist
        DoReConnectConn(conn, to, source, destination, oldFd);
      } else {
        // create default connection
        conn = CreateDefaultConn(to);
        if (conn == nullptr) {
          return;
        }
      }
      int ret = DoConnect(to, conn, TCPComm::EventCallBack, TCPComm::WriteCallBack, TCPComm::ReadCallBack);
      if (ret < 0) {
        if (conn->socket_operation != nullptr) {
          delete conn->socket_operation;
          conn->socket_operation = nullptr;
        }
        if (oldFd != -1) {
          conn->socket_fd = oldFd;
        }
        MS_LOG(ERROR) << "connect fail and reconnect fail source:" << std::string(source).c_str()
                      << ",destination:" << std::string(destination).c_str();
        ConnectionPool::GetConnectionPool()->CloseConnection(conn);
        return;
      }
      if (oldFd != -1) {
        if (ConnectionPool::GetConnectionPool()->ReverseConnInfo(oldFd, conn->socket_fd)) {
        }
        // else not found
      } else {
        ConnectionPool::GetConnectionPool()->AddConnection(conn);
      }
      ConnectionPool::GetConnectionPool()->AddConnInfo(conn->socket_fd, source, destination, SendExitMsg);
      MS_LOG(INFO) << "reconnect fd:" << conn->socket_fd << ",source:" << std::string(source).c_str()
                   << ",destination:" << std::string(destination).c_str();
    });
  });
}

void TCPComm::Finalize() {
  if (send_event_loop_ != nullptr) {
    MS_LOG(INFO) << "delete send event loop";
    send_event_loop_->Finalize();
    delete send_event_loop_;
    send_event_loop_ = nullptr;
  }

  if (recv_event_loop_ != nullptr) {
    MS_LOG(INFO) << "delete recv event loop";
    recv_event_loop_->Finalize();
    delete recv_event_loop_;
    recv_event_loop_ = nullptr;
  }

  if (server_fd_ > 0) {
    close(server_fd_);
    server_fd_ = -1;
  }
}

uint64_t TCPComm::GetInBufSize() { return 1; }

uint64_t TCPComm::GetOutBufSize() { return output_buf_size_; }

bool TCPComm::IsHttpMsg() { return is_http_msg_; }
}  // namespace rpc
}  // namespace distributed
}  // namespace mindspore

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

#include "distributed/rpc/tcp/tcp_socket_operation.h"
#include "distributed/rpc/tcp/connection_pool.h"

#include "distributed/rpc/tcp/connection.h"

namespace mindspore {
namespace distributed {
namespace rpc {
std::mutex Connection::conn_mutex;

// Handle socket events like read/write.
void SocketEventHandler(int fd, uint32_t events, void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);

  if (fd != conn->socket_fd) {
    MS_LOG(ERROR) << "conn invalid reuse,del & close fd:" << fd << ",connfd:" << conn->socket_fd << ",event:" << events;
    conn->recv_event_loop->DeleteEpollEvent(fd);
    conn->state = ConnectionState::DISCONNECTING;
    if (conn->event_callback != nullptr) {
      conn->event_callback(conn);
    } else {
      MS_LOG(ERROR) << "event_callback is null fd=" << fd << ",events=" << events;
    }
    return;
  }
  // Handle write event.
  if (events & EPOLLOUT) {
    (void)conn->recv_event_loop->UpdateEpollEvent(fd, EPOLLIN | EPOLLHUP | EPOLLERR);
    if (conn->write_callback != nullptr) {
      conn->write_callback(conn);
    }
  }
  // Handle read event.
  if (events & EPOLLIN) {
    if (conn->read_callback != nullptr) {
      conn->read_callback(conn);
    }
  }
  // Handle disconnect event.
  if (conn->state == ConnectionState::DISCONNECTING ||
      (conn->recv_message_type != ParseType::KHTTP_REQ && conn->recv_message_type != ParseType::KHTTP_RSP &&
       (events & (uint32_t)(EPOLLHUP | EPOLLRDHUP | EPOLLERR)))) {
    if (conn->recv_message_type == ParseType::KMSG) {
      MS_LOG(INFO) << "event value fd:" << fd << ",events:" << events << ",state:" << conn->state
                   << ",errcode:" << conn->error_code << ",errno:" << errno << ",to:" << conn->destination.c_str()
                   << ",type:" << conn->recv_message_type << ",remote:" << conn->is_remote;
    }
    conn->state = ConnectionState::DISCONNECTING;
    if (conn->event_callback != nullptr) {
      conn->event_callback(conn);
    } else {
      MS_LOG(ERROR) << "event_callback is null fd=" << fd << ",events=" << events;
    }
  }
}

// Handle new connect event.
void NewConnectEventHandler(int fd, uint32_t events, void *context) {
  int retval = 0;
  ;
  Connection *conn = reinterpret_cast<Connection *>(context);
  conn->socket_operation->NewConnEventHandler(fd, events, context);

  if (conn->state == ConnectionState::DISCONNECTING) {
    conn->Disconnect(fd);
    return;
  } else if (conn->state != ConnectionState::CONNECTED) {
    // The handshake is not complete
    return;
  }

  retval = conn->recv_event_loop->DeleteEpollEvent(fd);
  if (retval) {
    MS_LOG(ERROR) << "epoll remove connect handler fail fd:" << fd;
    return;
  }

  retval = conn->recv_event_loop->SetEventHandler(conn->socket_fd, EPOLLIN | EPOLLHUP | EPOLLRDHUP | EPOLLERR,
                                                  SocketEventHandler, reinterpret_cast<void *>(conn));
  if (retval != BUS_OK) {
    MS_LOG(ERROR) << "add socket event handler fail fd:" << fd << ",events:" << events;
    conn->Disconnect(fd);
    return;
  }

  conn->write_callback(conn);
  SocketEventHandler(fd, events, context);
  return;
}

Connection::Connection()
    : socket_fd(-1),
      deleted(false),
      is_remote(false),
      type(TYPE_TCP),
      socket_operation(nullptr),
      state(INIT),
      send_event_loop(nullptr),
      recv_event_loop(nullptr),
      send_metrics(new SendMetrics()),
      send_message(nullptr),
      recv_message(nullptr),
      recv_state(MSG_HEADER),
      total_recv_len(0),
      total_send_len(0),
      recv_len(0),
      event_callback(nullptr),
      succ_callback(nullptr),
      write_callback(nullptr),
      read_callback(nullptr),
      output_buffer_size(0),
      error_code(0) {
  // Initialize the recv kernel message structure.
  recv_kernel_msg.msg_control = nullptr;
  recv_kernel_msg.msg_controllen = 0;
  recv_kernel_msg.msg_flags = 0;
  recv_kernel_msg.msg_name = nullptr;
  recv_kernel_msg.msg_namelen = 0;
  recv_kernel_msg.msg_iov = recv_io_vec;
  recv_kernel_msg.msg_iovlen = RECV_MSG_IO_VEC_LEN;

  // Initialize the send message header.
  for (unsigned int i = 0; i < BUSMAGIC_LEN; i++) {
    if (i < BUS_MAGICID.size()) {
      send_msg_header.magic[i] = BUS_MAGICID[i];
    } else {
      send_msg_header.magic[i] = '\0';
    }
  }

  // Initialize the send kernel message structure.
  send_kernel_msg.msg_control = nullptr;
  send_kernel_msg.msg_controllen = 0;
  send_kernel_msg.msg_flags = 0;
  send_kernel_msg.msg_name = nullptr;
  send_kernel_msg.msg_namelen = 0;
  send_kernel_msg.msg_iov = send_io_vec;
  send_kernel_msg.msg_iovlen = SEND_MSG_IO_VEC_LEN;
}

int Connection::Initialize() {
  InitSocketOperation();
  return AddConnnectEventHandler();
}

void Connection::InitSocketOperation() {
  if (socket_operation != nullptr) {
    return;
  }
  socket_operation = new (std::nothrow) TCPSocketOperation();
  BUS_OOM_EXIT(socket_operation);
}

bool Connection::ReconnectSourceSocket(int fd, uint32_t events, int *soError, uint32_t error) {
  int retval = 0;
  socklen_t len = sizeof(*soError);

  retval = recv_event_loop->DeleteEpollEvent(fd);
  if (retval) {
    MS_LOG(ERROR) << "DelFd fail fd:" << fd << ",ev:" << events;
    return false;
  }

  retval = getsockopt(fd, SOL_SOCKET, SO_ERROR, soError, &len);
  if (retval) {
    *soError = errno;
  }
  if (*soError || error) {
    return false;
  }
  retval = recv_event_loop->SetEventHandler(socket_fd, EPOLLIN | EPOLLHUP | EPOLLRDHUP | EPOLLERR, SocketEventHandler,
                                            reinterpret_cast<void *>(this));
  if (retval != BUS_OK) {
    MS_LOG(ERROR) << "add socket event handler fail fd=" << fd << ",events=" << events;
    return false;
  }
  return true;
}

void Connection::Disconnect(int fd) {
  if (LOG_CHECK_EVERY_N()) {
    MS_LOG(INFO) << "new con fail fd:" << fd << ",state:" << state << ",errno:" << errno
                 << ",to:" << destination.c_str() << ",type:" << recv_message_type;
  }
  state = ConnectionState::DISCONNECTING;
  event_callback(this);
  return;
}

void Connection::Close() {
  if (recv_event_loop != nullptr) {
    recv_event_loop->DeleteEpollEvent(socket_fd);
  }
  if (!destination.empty()) {
    if (recv_message != nullptr) {
      delete recv_message;
    }
  }

  if (total_send_len != 0 && send_message != nullptr) {
    delete send_message;
  }

  MessageBase *tmpMsg = nullptr;
  while (!send_message_queue.empty()) {
    tmpMsg = send_message_queue.front();
    send_message_queue.pop();
    delete tmpMsg;
  }

  if (socket_operation != nullptr) {
    socket_operation->Close(this);
    delete socket_operation;
  }

  if (send_metrics != nullptr) {
    delete send_metrics;
  }
}

int Connection::ReceiveMessage(IOMgr::MessageHandler msgHandler) {
  bool ok = ParseMessage();
  // If no message parsed, wait for next read
  if (!ok) {
    if (state == ConnectionState::DISCONNECTING) {
      return -1;
    }
    return 0;
  }

  if (destination.empty()) {
    std::string fromUrl = recv_message->from;
    size_t index = fromUrl.find("@");
    if (index != std::string::npos) {
      destination = fromUrl.substr(index + 1);
      MS_LOG(INFO) << "new conn fd:" << socket_fd << " to:" << destination.c_str();

      Connection::conn_mutex.lock();
      ConnectionPool::GetConnectionPool()->SetConnPriority(destination, false, ConnectionPriority::PRI_LOW);
      state = ConnectionState::CONNECTED;
      ConnectionPool::GetConnectionPool()->AddConnection(this);
      Connection::conn_mutex.unlock();
    }
  }
  std::unique_ptr<MessageBase> msg(recv_message);
  recv_message = nullptr;

  // Call msg handler if set
  if (msgHandler != nullptr) {
    msgHandler(std::move(msg));
  } else {
    MS_LOG(INFO) << "message handler was not found";
  }
  return 1;
}

void Connection::CheckMessageType() {
  std::lock_guard<std::mutex> lock(Connection::conn_mutex);
  if (recv_message_type != ParseType::UNKNOWN) {
    return;
  }

  std::string magicID = "";
  magicID.resize(BUS_MAGICID.size());
  char *buf = const_cast<char *>(magicID.data());

  int size = socket_operation->ReceivePeek(this, buf, BUS_MAGICID.size());
  if (size < static_cast<int>(BUS_MAGICID.size())) {
    if (size == 0) {
      MS_LOG(INFO) << "recvmsg fd:" << socket_fd << ",size:" << size
                   << ",magicSize:" << static_cast<int>(BUS_MAGICID.size()) << ",errno:" << errno;
      state = ConnectionState::DISCONNECTING;
    }
    return;
  }
  if (BUS_MAGICID == magicID) {
    recv_state = State::MSG_HEADER;
    recv_message_type = ParseType::KMSG;
  }
  return;
}

string Connection::GenerateHttpMessage(MessageBase *msg) {
  static const std::string postLineBegin = std::string() + "POST /";
  static const std::string postLineEnd = std::string() + " HTTP/1.1\r\n";
  static const std::string userAgentLineBegin = std::string() + "User-Agent: libprocess/";
  static const std::string fromLineBegin = std::string() + "Libprocess-From: ";
  static const std::string connectLine = std::string() + "Connection: Keep-Alive\r\n";
  static const std::string hostLine = std::string() + "Host: \r\n";
  static const std::string chunkedBeginLine = std::string() + "Transfer-Encoding: chunked\r\n\r\n";
  static const std::string chunkedEndLine = std::string() + "\r\n" + "0\r\n" + "\r\n";
  static const std::string commonEndLine = std::string() + "\r\n";

  std::string postLine;
  if (msg->To().Name() != "") {
    postLine = postLineBegin + msg->To().Name() + "/" + msg->Name() + postLineEnd;
  } else {
    postLine = postLineBegin + msg->Name() + postLineEnd;
  }

  std::string userAgentLine = userAgentLineBegin + msg->From().Name() + "@" + advertise_addr_ + commonEndLine;
  std::string fromLine = fromLineBegin + msg->From().Name() + "@" + advertise_addr_ + commonEndLine;

  if (msg->Body().size() > 0) {
    std::ostringstream bodyLine;
    bodyLine << std::hex << msg->Body().size() << "\r\n";
    bodyLine.write(msg->Body().data(), msg->Body().size());
    return postLine + userAgentLine + fromLine + connectLine + hostLine + chunkedBeginLine + bodyLine.str() +
           chunkedEndLine;
  }
  return postLine + userAgentLine + fromLine + connectLine + hostLine + commonEndLine;
}

void Connection::FillSendMessage(MessageBase *msg, const std::string &advertiseUrl, bool isHttpKmsg) {
  int i = 0;
  if (msg->type == MessageBase::Type::KMSG) {
    if (!isHttpKmsg) {
      send_to = msg->to;
      send_from = msg->from.Name() + "@" + advertiseUrl;

      send_msg_header.name_len = htonl(static_cast<uint32_t>(msg->name.size()));
      send_msg_header.to_len = htonl(static_cast<uint32_t>(send_to.size()));
      send_msg_header.from_len = htonl(static_cast<uint32_t>(send_from.size()));
      send_msg_header.body_len = htonl(static_cast<uint32_t>(msg->body.size()));

      send_io_vec[i].iov_base = &send_msg_header;
      send_io_vec[i].iov_len = sizeof(send_msg_header);
      ++i;
      send_io_vec[i].iov_base = const_cast<char *>(msg->name.data());
      send_io_vec[i].iov_len = msg->name.size();
      ++i;
      send_io_vec[i].iov_base = const_cast<char *>(send_to.data());
      send_io_vec[i].iov_len = send_to.size();
      ++i;
      send_io_vec[i].iov_base = const_cast<char *>(send_from.data());
      send_io_vec[i].iov_len = send_from.size();
      ++i;
      send_io_vec[i].iov_base = const_cast<char *>(msg->body.data());
      send_io_vec[i].iov_len = msg->body.size();
      ++i;
      send_kernel_msg.msg_iov = send_io_vec;
      send_kernel_msg.msg_iovlen = i;
      total_send_len =
        sizeof(send_msg_header) + msg->name.size() + send_to.size() + send_from.size() + msg->body.size();
      send_message = msg;

      // update metrics
      send_metrics->UpdateMax(msg->body.size());
      send_metrics->last_send_msg_name = msg->name;

      return;
    } else {
      if (advertise_addr_.empty()) {
        size_t index = advertiseUrl.find(URL_PROTOCOL_IP_SEPARATOR);
        if (index == std::string::npos) {
          advertise_addr_ = advertiseUrl;
        } else {
          advertise_addr_ = advertiseUrl.substr(index + strlen(URL_PROTOCOL_IP_SEPARATOR));
        }
      }
      msg->body = GenerateHttpMessage(msg);
    }

    send_io_vec[i].iov_base = const_cast<char *>(msg->body.data());
    send_io_vec[i].iov_len = msg->body.size();
    ++i;
    send_kernel_msg.msg_iov = send_io_vec;
    send_kernel_msg.msg_iovlen = i;
    total_send_len = msg->body.size();
    send_message = msg;

    // update metrics
    send_metrics->UpdateMax(msg->body.size());
    send_metrics->last_send_msg_name = msg->name;
  }
}

void Connection::FillRecvMessage() {
  size_t recvNameLen = static_cast<size_t>(recv_msg_header.name_len);
  size_t recvToLen = static_cast<size_t>(recv_msg_header.to_len);
  size_t recvFromLen = static_cast<size_t>(recv_msg_header.from_len);
  size_t recvBodyLen = static_cast<size_t>(recv_msg_header.body_len);
  if (recvNameLen > MAX_KMSG_NAME_LEN || recvToLen > MAX_KMSG_TO_LEN || recvFromLen > MAX_KMSG_FROM_LEN ||
      recvBodyLen > MAX_KMSG_BODY_LEN) {
    MS_LOG(ERROR) << "Drop invalid tcp data.";
    state = ConnectionState::DISCONNECTING;
    return;
  }

  int i = 0;
  MessageBase *msg = new (std::nothrow) MessageBase();
  BUS_OOM_EXIT(msg);

  msg->name.resize(recvNameLen);
  recv_to.resize(recvToLen);
  recv_from.resize(recvFromLen);
  msg->body.resize(recvBodyLen);

  recv_io_vec[i].iov_base = const_cast<char *>(msg->name.data());
  recv_io_vec[i].iov_len = msg->name.size();
  ++i;
  recv_io_vec[i].iov_base = const_cast<char *>(recv_to.data());
  recv_io_vec[i].iov_len = recv_to.size();
  ++i;
  recv_io_vec[i].iov_base = const_cast<char *>(recv_from.data());
  recv_io_vec[i].iov_len = recv_from.size();
  ++i;
  recv_io_vec[i].iov_base = const_cast<char *>(msg->body.data());
  recv_io_vec[i].iov_len = msg->body.size();
  ++i;

  recv_kernel_msg.msg_iov = recv_io_vec;
  recv_kernel_msg.msg_iovlen = i;
  total_recv_len = msg->name.size() + recv_to.size() + recv_from.size() + msg->body.size();
  recv_message = msg;
}

int Connection::AddConnnectEventHandler() {
  return recv_event_loop->SetEventHandler(socket_fd, EPOLLIN | EPOLLHUP | EPOLLERR, NewConnectEventHandler,
                                          reinterpret_cast<void *>(this));
}

bool Connection::ParseMessage() {
  std::string magicID = "";
  int retval = 0;
  uint32_t recvLen = 0;
  char *recvBuf = nullptr;

  switch (recv_state) {
    // Parse message header.
    case State::MSG_HEADER:
      recvBuf = reinterpret_cast<char *>(&recv_msg_header) + recv_len;
      retval = socket_operation->Receive(this, recvBuf, sizeof(MessageHeader) - recv_len, recvLen);
      if (retval < 0) {
        state = ConnectionState::DISCONNECTING;
        recv_len += recvLen;
        return false;
      }
      if ((recvLen + recv_len) != sizeof(MessageHeader)) {
        recv_len += recvLen;
        return false;
      }
      recv_len = 0;

      if (strncmp(recv_msg_header.magic, BUS_MAGICID.c_str(), BUS_MAGICID.size()) != 0) {
        MS_LOG(ERROR) << "check magicid fail, BUS_MAGICID:" << BUS_MAGICID.c_str()
                      << ",recv magicID:" << magicID.c_str();
        state = ConnectionState::DISCONNECTING;
        return false;
      }
      ReorderHeader(&recv_msg_header);
      FillRecvMessage();
      if (state == ConnectionState::DISCONNECTING) {
        return false;
      }
      recv_state = State::BODY;

    // Parse message body.
    case State::BODY:
      retval = socket_operation->ReceiveMessage(this, &recv_kernel_msg, total_recv_len);
      if (retval != static_cast<int>(total_recv_len)) {
        if (retval < 0) {
          state = ConnectionState::DISCONNECTING;
          return false;
        }
        total_recv_len -= retval;
        return false;
      }
      recv_state = State::MSG_HEADER;
      break;
    default:
      return false;
  }
  return true;
}

void Connection::ReorderHeader(MessageHeader *header) {
  header->name_len = ntohl(header->name_len);
  header->to_len = ntohl(header->to_len);
  header->from_len = ntohl(header->from_len);
  header->body_len = ntohl(header->body_len);
}

}  // namespace rpc
}  // namespace distributed
}  // namespace mindspore

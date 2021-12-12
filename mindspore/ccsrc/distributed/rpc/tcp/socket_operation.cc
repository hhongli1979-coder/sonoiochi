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

#include <arpa/inet.h>
#include <securec.h>
#include <csignal>
#include <system_error>
#include <netinet/tcp.h>
#include <unistd.h>

#include "actor/log.h"
#include "distributed/rpc/tcp/constants.h"
#include "distributed/rpc/tcp/socket_operation.h"

namespace mindspore {
namespace distributed {
namespace rpc {
int SocketOperation::SetSocketKeepAlive(int fd, int keepalive, int keepidle, int keepinterval, int keepcount) {
  int optionVal = 0;
  int ret = 0;

  optionVal = keepalive;
  ret = setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    MS_LOG(ERROR) << "setsockopt SO_KEEPALIVE fail, fd:" << fd << ",errno:" << errno;
    return -1;
  }

  // Send first probe after `interval' seconds.
  optionVal = keepidle;
  ret = setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    MS_LOG(ERROR) << "setsockopt TCP_KEEPIDLE fail, fd:" << fd << ",errno:" << errno;
    return -1;
  }

  // Send next probes after the specified interval.
  optionVal = keepinterval;
  ret = setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    MS_LOG(ERROR) << "setsockopt TCP_KEEPINTVL fail, fd:" << fd << ",errno:" << errno;
    return -1;
  }

  /* Consider the socket in error state after three we send three ACK
   * probes without getting a reply. */
  optionVal = keepcount;
  ret = setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    MS_LOG(ERROR) << "setsockopt TCP_KEEPCNT fail, fd:" << fd << ",errno:" << errno;
    return -1;
  }
  return 0;
}

int SocketOperation::SetSocketOptions(int sock_fd) {
  int optionVal = 1;
  int ret = 0;

  ret = setsockopt(sock_fd, SOL_SOCKET, SO_REUSEADDR, &optionVal, sizeof(optionVal));
  if (ret) {
    MS_LOG(ERROR) << "setsockopt SO_REUSEADDR fail, fd:" << sock_fd << ",errno:" << errno;
    return -1;
  }

  ret = setsockopt(sock_fd, IPPROTO_TCP, TCP_NODELAY, &optionVal, sizeof(optionVal));
  if (ret) {
    MS_LOG(ERROR) << "setsockopt TCP_NODELAY fail, fd:" << sock_fd << ",errno:" << errno;
    return -1;
  }

  ret = SetSocketKeepAlive(sock_fd, SOCKET_KEEPALIVE, SOCKET_KEEPIDLE, SOCKET_KEEPINTERVAL, SOCKET_KEEPCOUNT);
  if (ret) {
    MS_LOG(WARNING) << "setsockopt keep alive fail, fd:" << sock_fd;
  }
  return 0;
}

int SocketOperation::CreateServerSocket(sa_family_t family) {
  int ret = 0;
  int fd = 0;

  // Create server socket
  fd = ::socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    MS_LOG(WARNING) << "create socket fail:" << errno;
    return -1;
  }

  ret = SetSocketOptions(fd);
  if (ret < 0) {
    close(fd);
    return -1;
  }
  return fd;
}

uint16_t SocketOperation::GetPort(const std::string &url) {
  uint16_t port;

  size_t index = url.rfind(URL_IP_PORT_SEPARATOR);
  if (index == std::string::npos) {
    MS_LOG(INFO) << "Couldn't the charater :, url: " << url.c_str();
    return 0;
  }

  try {
    port = (uint16_t)std::stoul(url.substr(index + URL_IP_PORT_SEPARATOR.length()));
  } catch (...) {
    MS_LOG(ERROR) << "Couldn't find port in url: " << url.c_str();
    return 0;
  }

  return port;
}

std::string SocketOperation::GetIP(const std::string &url) {
  size_t index1 = url.find("[");
  if (index1 == std::string::npos) {
    index1 = url.find(URL_PROTOCOL_IP_SEPARATOR);
    if (index1 == std::string::npos) {
      index1 = 0;
    } else {
      index1 = index1 + URL_PROTOCOL_IP_SEPARATOR.length();
    }
  } else {
    index1 = index1 + 1;
  }

  size_t index2 = url.find("]");
  if (index2 == std::string::npos) {
    index2 = url.rfind(URL_IP_PORT_SEPARATOR);
    if (index2 == std::string::npos) {
      MS_LOG(INFO) << "Couldn't  the charater :, url:" << url.c_str();
      return "";
    }
  }

  if (index1 > index2) {
    MS_LOG(INFO) << "parse ip failed, url:" << url.c_str();
    return "";
  }

  std::string ip = url.substr(index1, index2 - index1);
  SocketAddress addr;

  int result = inet_pton(AF_INET, ip.c_str(), &addr.saIn.sin_addr);
  if (result <= 0) {
    result = inet_pton(AF_INET6, ip.c_str(), &addr.saIn6.sin6_addr);
    if (result <= 0) {
      MS_LOG(INFO) << "parse ip failed,result:" << result << ",url:" << url.c_str();
      return "";
    }
  }
  return ip;
}

bool SocketOperation::GetSockAddr(const std::string &url, SocketAddress &addr) {
  std::string ip;
  uint16_t port = 0;

  (void)memset_s(&addr, sizeof(addr), 0, sizeof(addr));

  size_t index1 = url.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index1 == std::string::npos) {
    index1 = 0;
  } else {
    index1 = index1 + URL_PROTOCOL_IP_SEPARATOR.length();
  }

  size_t index2 = url.rfind(':');
  if (index2 == std::string::npos) {
    MS_LOG(ERROR) << "Couldn't find the charater colon.";
    return false;
  }

  ip = url.substr(index1, index2 - index1);

  if (ip.empty()) {
    MS_LOG(ERROR) << "Couldn't find ip in url:" << url.c_str();
    return false;
  }

  try {
    port = (uint16_t)std::stoul(url.substr(index2 + URL_IP_PORT_SEPARATOR.length()));
  } catch (const std::system_error &e) {
    MS_LOG(ERROR) << "Couldn't find port in url:" << url.c_str();
    return false;
  }

  int result = inet_pton(AF_INET, ip.c_str(), &addr.saIn.sin_addr);
  if (result > 0) {
    addr.saIn.sin_family = AF_INET;
    addr.saIn.sin_port = htons(port);
    return true;
  }

  result = inet_pton(AF_INET6, ip.c_str(), &addr.saIn6.sin6_addr);
  if (result > 0) {
    addr.saIn6.sin6_family = AF_INET6;
    addr.saIn6.sin6_port = htons(port);
    return true;
  }

  MS_LOG(ERROR) << "parse ip failed,result:" << result << ",url:" << url.c_str();
  return false;
}

uint16_t SocketOperation::GetPort(int fd) {
  uint16_t port = 0;
  int retval = 0;
  union SocketAddress isa;
  socklen_t isaLen = sizeof(struct sockaddr_storage);

  retval = getsockname(fd, &isa.sa, &isaLen);
  if (retval) {
    MS_LOG(INFO) << "getsockname fail fd:" << fd << ",ret:" << retval << ",errno:" << errno;
    return port;
  }

  if (isa.sa.sa_family == AF_INET) {
    port = ntohs(isa.saIn.sin_port);
  } else if (isa.sa.sa_family == AF_INET6) {
    port = ntohs(isa.saIn6.sin6_port);
  } else {
    MS_LOG(INFO) << "getsockname unknown fd:" << fd << ",family:" << isa.sa.sa_family;
  }
  return port;
}

std::string SocketOperation::GetPeer(int sock_fd) {
  std::string peer;
  int retval = 0;
  union SocketAddress isa;
  socklen_t isaLen = sizeof(struct sockaddr_storage);

  retval = getpeername(sock_fd, &isa.sa, &isaLen);
  if (retval < 0) {
    MS_LOG(INFO) << "getpeername fail fd:" << sock_fd << ",ret:" << retval << ",errno:" << errno;
    return peer;
  }

  char ipdotdec[IP_LEN_MAX];
  if (isa.sa.sa_family == AF_INET) {
    inet_ntop(AF_INET, reinterpret_cast<void *>(&isa.saIn.sin_addr), ipdotdec, IP_LEN_MAX);
    peer = std::string(ipdotdec) + ":" + std::to_string(ntohs(isa.saIn.sin_port));
  } else if (isa.sa.sa_family == AF_INET6) {
    inet_ntop(AF_INET6, reinterpret_cast<void *>(&isa.saIn6.sin6_addr), ipdotdec, IP_LEN_MAX);
    peer = std::string(ipdotdec) + ":" + std::to_string(ntohs(isa.saIn6.sin6_port));
  } else {
    MS_LOG(INFO) << "getpeername unknown fd:" << sock_fd << ",family:" << isa.sa.sa_family;
  }
  return peer;
}

int SocketOperation::Connect(int sock_fd, const struct sockaddr *sa, socklen_t saLen, uint16_t &boundPort) {
  int retval = 0;

  retval = connect(sock_fd, sa, saLen);
  if (retval != 0) {
    if (errno == EINPROGRESS) {
      /* set iomux for write event */
    } else {
      MS_LOG(ERROR) << "tcp connect fail fd:" << sock_fd << ",ret:" << retval << ",errno:" << errno;
      return retval;
    }
  }

  // to get local port
  boundPort = GetPort(sock_fd);
  if (boundPort == 0) {
    return BUS_ERROR;
  }
  return BUS_OK;
}

int SocketOperation::Listen(const std::string &url) {
  int listenFd = 0;
  SocketAddress addr;

  if (!GetSockAddr(url, addr)) {
    return -1;
  }

  // create server socket
  listenFd = CreateServerSocket(addr.sa.sa_family);
  if (listenFd < 0) {
    MS_LOG(ERROR) << "create socket fail, url:" << url.c_str();
    ;
    return -1;
  }

  // bind
  if (::bind(listenFd, (struct sockaddr *)&addr, sizeof(SocketAddress))) {
    MS_LOG(ERROR) << "bind fail, url:" << url.c_str();
    ;
    close(listenFd);
    return -1;
  }

  // listen
  if (::listen(listenFd, SOCKET_LISTEN_BACKLOG)) {
    MS_LOG(ERROR) << "listen fail, fd:" << listenFd << ",errno:" << errno << ",url:" << url.c_str();
    ;
    close(listenFd);
    return -1;
  }
  return listenFd;
}

int SocketOperation::Accept(int sock_fd) {
  SocketAddress storage;
  socklen_t length = sizeof(storage);

  // accept connection
  auto acceptFd = ::accept4(sock_fd, (struct sockaddr *)&storage, &length, SOCK_NONBLOCK | SOCK_CLOEXEC);
  if (acceptFd < 0) {
    MS_LOG(ERROR) << "accept fail,errno:" << errno << ",server:" << sock_fd;
    return acceptFd;
  }
  SetSocketOptions(acceptFd);
  return acceptFd;
}

}  // namespace rpc
}  // namespace distributed
}  // namespace mindspore

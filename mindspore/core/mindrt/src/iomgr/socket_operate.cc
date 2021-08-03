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

#include "iomgr/socket_operate.h"
#include <arpa/inet.h>
#include <csignal>
#include <system_error>
#include "actor/log.h"
#include "actor/iomgr.h"
#include "securec/include/securec.h"

constexpr int IP_LEN_MAX = 128;
namespace mindspore {
int SocketOperate::SetSocketKeepAlive(int fd, int keepalive, int keepidle, int keepinterval, int keepcount) {
  int optionVal;
  int ret;

  optionVal = keepalive;
  ret = setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                      "setsockopt SO_KEEPALIVE fail, fd:%d,errno:%d", fd, errno);
    return -1;
  }

  // Send first probe after `interval' seconds.
  optionVal = keepidle;
  ret = setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                      "setsockopt TCP_KEEPIDLE fail, fd:%d,errno:%d", fd, errno);
    return -1;
  }

  // Send next probes after the specified interval.
  optionVal = keepinterval;
  ret = setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                      "setsockopt TCP_KEEPINTVL fail, fd:%d,errno:%d", fd, errno);
    return -1;
  }

  /* Consider the socket in error state after three we send three ACK
   * probes without getting a reply. */
  optionVal = keepcount;
  ret = setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &optionVal, sizeof(optionVal));
  if (ret < 0) {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                      "setsockopt TCP_KEEPCNT fail, fd:%d,errno:%d", fd, errno);

    return -1;
  }

  return 0;
}

int SocketOperate::SetSocket(int fd) {
  int optionVal = 1;
  int ret;

  ret = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &optionVal, sizeof(optionVal));
  if (ret) {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                      "setsockopt SO_REUSEADDR fail, fd:%d,errno:%d", fd, errno);
    return -1;
  }

  ret = setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &optionVal, sizeof(optionVal));
  if (ret) {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                      "setsockopt TCP_NODELAY fail, fd:%d,errno:%d", fd, errno);
    return -1;
  }
  ret = SetSocketKeepAlive(fd, SOCKET_KEEPALIVE, SOCKET_KEEPIDLE, SOCKET_KEEPINTERVAL, SOCKET_KEEPCOUNT);
  if (ret) {
    //        ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                      "setsockopt keep alive fail, fd:%d", fd);
  }
  return 0;
}

int SocketOperate::CreateSocket(sa_family_t family) {
  int ret;
  int fd;

  // create server socket
  fd = ::socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    //  ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "create socket fail:%d", errno);
    return -1;
  }

  ret = SetSocket(fd);
  if (ret < 0) {
    close(fd);
    return -1;
  }

  return fd;
}

// protocol://ip:port
// protocol://[ip]:port
uint16_t SocketOperate::GetPort(const std::string &url) {
  uint16_t port;

  size_t index = url.rfind(URL_IP_PORT_SEPARATOR);
  if (index == std::string::npos) {
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
    //                            "Couldn't  the character :, url: %s", "%s", url.c_str());
    return 0;
  }

  try {
    port = (uint16_t)std::stoul(url.substr(index + sizeof(URL_IP_PORT_SEPARATOR) - 1));
  } catch (...) {
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                            "Couldn't find port in url: %s", "%s", url.c_str());
    return 0;
  }

  return port;
}

std::string SocketOperate::GetIP(const std::string &url) {
  size_t index1 = url.find("[");
  if (index1 == std::string::npos) {
    index1 = url.find(URL_PROTOCOL_IP_SEPARATOR);
    if (index1 == std::string::npos) {
      index1 = 0;
    } else {
      index1 = index1 + sizeof(URL_PROTOCOL_IP_SEPARATOR) - 1;
    }
  } else {
    index1 = index1 + 1;
  }

  size_t index2 = url.find("]");
  if (index2 == std::string::npos) {
    index2 = url.rfind(URL_IP_PORT_SEPARATOR);
    if (index2 == std::string::npos) {
      //            ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
      //                                "Couldn't  the character :, url:%s", "%s", url.c_str());
      return "";
    }
  }

  if (index1 > index2) {
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "parse ip failed,%s",
    //        "url:%s",
    //                            url.c_str());
    return "";
  }

  std::string ip = url.substr(index1, index2 - index1);
  IOSockaddr addr;

  int result = inet_pton(AF_INET, ip.c_str(), &addr.saIn.sin_addr);
  if (result <= 0) {
    result = inet_pton(AF_INET6, ip.c_str(), &addr.saIn6.sin6_addr);
    if (result <= 0) {
      //            ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "parse ip
      //            failed,%s",
      //                                "result:%d,url:%s", result, url.c_str());
      return "";
    }
  }

  return ip;
}

bool SocketOperate::GetSockAddr(const std::string &url, IOSockaddr &addr) {
  std::string ip;
  uint16_t port;

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(&addr, sizeof(addr), 0, sizeof(addr));

  size_t index1 = url.find(URL_PROTOCOL_IP_SEPARATOR);
  if (index1 == std::string::npos) {
    index1 = 0;
  } else {
    index1 = index1 + sizeof(URL_PROTOCOL_IP_SEPARATOR) - 1;
  }

  size_t index2 = url.rfind(':');
  if (index2 == std::string::npos) {
    //        ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                      "Couldn't find the character colon.");
    return false;
  }

  ip = url.substr(index1, index2 - index1);
  if (ip.empty()) {
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Couldn't find ip in
    //        url:%s",
    //                            "%s", url.c_str());
    return false;
  }

  try {
    port = (uint16_t)std::stoul(url.substr(index2 + sizeof(URL_IP_PORT_SEPARATOR) - 1));
  } catch (...) {
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                            "Couldn't find port in url:%s", "%s", url.c_str());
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

  //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "parse ip failed,%s",
  //                        "result:%d,url:%s", result, url.c_str());

  return false;
}

uint16_t SocketOperate::GetFdPort(int fd) {
  uint16_t port = 0;
  int retval;
  union IOSockaddr isa;
  socklen_t isaLen = sizeof(struct sockaddr_storage);

  retval = getsockname(fd, &isa.sa, &isaLen);
  if (retval) {
    //        ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
    //                      "getsockname fail]fd:%d,ret:%d,errno:%d", fd, retval, errno);
    return port;
  }

  if (isa.sa.sa_family == AF_INET) {
    port = ntohs(isa.saIn.sin_port);
  } else if (isa.sa.sa_family == AF_INET6) {
    port = ntohs(isa.saIn6.sin6_port);
  } else {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
    //                      "getsockname unknown]fd:%d,family:%d", fd, isa.sa.sa_family);
  }

  return port;
}

std::string SocketOperate::GetFdPeer(int fd) {
  std::string peer;
  int retval;
  union IOSockaddr isa;
  socklen_t isaLen = sizeof(struct sockaddr_storage);

  retval = getpeername(fd, &isa.sa, &isaLen);
  if (retval < 0) {
    //        ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
    //                      "getpeername fail]fd:%d,ret:%d,errno:%d", fd, retval, errno);
    return peer;
  }

  char ipdotdec[IP_LEN_MAX];
  if (isa.sa.sa_family == AF_INET) {
    inet_ntop(AF_INET, reinterpret_cast<void *>(&isa.saIn.sin_addr), ipdotdec, IP_LEN_MAX);
    peer = std::string(ipdotdec) + ":" + std::to_string(ntohs(isa.saIn.sin_port));
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                            "getpeername for ipv4 after accept]%s", "fd:%d,peer:%s", fd, peer.c_str());
  } else if (isa.sa.sa_family == AF_INET6) {
    inet_ntop(AF_INET6, reinterpret_cast<void *>(&isa.saIn6.sin6_addr), ipdotdec, IP_LEN_MAX);
    peer = std::string(ipdotdec) + ":" + std::to_string(ntohs(isa.saIn6.sin6_port));
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                            "getpeername for ipv6 after accept]%s", "fd:%d,peer:%s", fd, peer.c_str());
  } else {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
    //                      "getpeername unknown]fd:%d,family:%d", fd, isa.sa.sa_family);
  }

  return peer;
}

int SocketOperate::Connect(int fd, const struct sockaddr *sa, socklen_t saLen, uint16_t &boundPort) {
  int retval;

  retval = connect(fd, sa, saLen);
  if (retval != 0) {
    if (errno == EINPROGRESS) {
      //            ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
      //                          "connect in progress]fd:%d,ret:%d,errno:%d", fd, retval, errno);
      /* set iomux for write event */
    } else {
      //            ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                          "tcp connect fail]fd:%d,ret:%d,errno:%d", fd, retval, errno);
      return retval;
    }
  } else {
    //        ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //        "connect]fd:%d,ret:%d,errno:%d", fd,
    //                      retval, errno);
    /* handle in ev_handler */
  }

  // to get local port
  boundPort = GetFdPort(fd);
  if (boundPort == 0) {
    return MINDRT_ERROR;
  }

  //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "connect ok]fd:%d,localport:%d", fd,
  //                  boundPort);
  return MINDRT_OK;
}

int SocketOperate::listen(const std::string &url) {
  int listenFd;

  IOSockaddr addr;

  if (!GetSockAddr(url, addr)) {
    return -1;
  }

  // create server socket
  listenFd = CreateSocket(addr.sa.sa_family);
  if (listenFd < 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "create socket fail]%s",
    //    "url:%s",
    //                        url.c_str());
    return -1;
  }

  // bind
  if (::bind(listenFd, (struct sockaddr *)&addr, sizeof(IOSockaddr))) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "bind fail]%s",
    //                        "fd:%d,errno:%d,url:%s", listenFd, errno, url.c_str());
    close(listenFd);
    return -1;
  }

  // listen
  if (::listen(listenFd, SOCKET_LISTEN_BACKLOG)) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "listen fail]%s",
    //                        "fd:%d,errno:%d,url:%s", listenFd, errno, url.c_str());
    close(listenFd);
    return -1;
  }

  return listenFd;
}

int SocketOperate::Accept(int server) {
  IOSockaddr storage;
  socklen_t length = sizeof(storage);

  // accept connection
  auto acceptFd = ::accept4(server, (struct sockaddr *)&storage, &length, SOCK_NONBLOCK | SOCK_CLOEXEC);
  if (acceptFd < 0) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "accept fail,errno:%d,server:%d",
    //    errno,
    //                  server);
    return acceptFd;
  }
  SetSocket(acceptFd);

  return acceptFd;
}
}  // namespace mindspore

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

#include "tcp/tcp_socket.h"
#include <arpa/inet.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <atomic>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <csignal>
#include "securec/include/securec.h"
#include "actor/aid.h"
#include "actor/log.h"
#include "actor/msg.h"

namespace mindspore {
constexpr int EAGAIN_RETRY = 2;
int TCPSocketOperate::Pending(Connection *connection) { return 0; }

int TCPSocketOperate::RecvPeek(Connection *connection, char *recvBuf, uint32_t recvLen) {
  return recv(connection->fd, recvBuf, recvLen, MSG_PEEK);
}

int TCPSocketOperate::Recv(Connection *connection, char *recvBuf, uint32_t totRecvLen, uint32_t &recvLen) {
  char *curRecvBuf = recvBuf;
  int fd = connection->fd;

  recvLen = 0;
  while (recvLen != totRecvLen) {
    int retval = recv(fd, curRecvBuf, totRecvLen - recvLen, 0);
    if (retval > 0) {
      recvLen += retval;
      if (recvLen == totRecvLen) {
        return totRecvLen;
      }

      curRecvBuf = reinterpret_cast<char *>(curRecvBuf) + retval;
    } else if (retval < 0) {
      if (EAGAIN == errno) {
        //        ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
        //                      "recv msg EAGAIN]fd:%d,recvlen:%u,hasrecvlen:%u,errno:%d", fd, totRecvLen, recvLen,
        //                      errno);
        return recvLen;
      } else if (ECONNRESET == errno || ECONNABORTED == errno || ENOTCONN == errno || EPIPE == errno) {
        //        ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
        //                      "recv msg failed]fd:%d,recvlen:%u,hasrecvlen:%u,errno:%d", fd, totRecvLen, recvLen,
        //                      errno);
        connection->errCode = errno;
        return -1;
      } else {
        //        ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
        //                      "recv msg]fd:%d,recvlen:%u,hasrecvlen:%u,errno:%d", fd, totRecvLen, recvLen, errno);

        return recvLen;
      }
    } else {
      // errno is not EAGAIN
      //      ICTSBASE_LOG3(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
      //                    "tcp transport got EOF]fd:%d,recvlen:%u,hasrecvlen:%u", fd, totRecvLen, recvLen);
      connection->errCode = errno;
      return -1;
    }
  }

  return recvLen;
}

int TCPSocketOperate::Recvmsg(Connection *connection, struct msghdr *recvMsg, uint32_t recvLen) {
  unsigned int i;
  uint32_t totalRecvLen = recvLen;
  unsigned int tmpLen;
  int fd = connection->fd;

  if (totalRecvLen == 0) {
    return 0;
  }

  while (totalRecvLen) {
    int retval = recvmsg(fd, recvMsg, 0);
    if (retval > 0) {
      totalRecvLen -= retval;

      if (totalRecvLen == 0) {
        recvMsg->msg_iovlen = 0;
        break;
      }

      tmpLen = 0;
      for (i = 0; i < recvMsg->msg_iovlen; i++) {
        if (recvMsg->msg_iov[i].iov_len + tmpLen <= (size_t)retval) {
          tmpLen += recvMsg->msg_iov[i].iov_len;
        } else {
          recvMsg->msg_iov[i].iov_len -= (retval - tmpLen);
          recvMsg->msg_iov[i].iov_base =
            reinterpret_cast<char *>(recvMsg->msg_iov[i].iov_base) + static_cast<int>(retval) - tmpLen;

          recvMsg->msg_iov = &recvMsg->msg_iov[i];
          recvMsg->msg_iovlen -= i;
          break;
        }
      }
      continue;
    }

    int recvRet = TraceRecvmsgErr(retval, fd, recvLen, recvLen - totalRecvLen);
    if (recvRet == -1) {
      connection->errCode = errno;
    }
    return recvRet;
  }

  return recvLen;
}

int TCPSocketOperate::Sendmsg(Connection *connection, struct msghdr *sendMsg, uint32_t &sendLen) {
  int eagainCount = EAGAIN_RETRY;
  uint32_t totalLen = sendLen;
  int fd = connection->fd;

  while (sendLen != 0) {
    int retval = sendmsg(fd, sendMsg, MSG_NOSIGNAL);
    if (retval < 0) {
      if (errno != EAGAIN) {
        //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "sendmsg failed,
        //        fd:%d,errno:%d", fd,
        //                      errno);
        connection->errCode = errno;
        return -1;
      } else if (eagainCount-- == 0) {
        //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "sendmsg failed,
        //        fd:%d,errno:%d", fd,
        //                      errno);
        return 0;
      }
    } else {
      sendLen -= retval;

      if (sendLen == 0) {
        sendMsg->msg_iovlen = 0;
        break;
      }

      uint32_t tmpBytes = 0;
      for (size_t i = 0; i < sendMsg->msg_iovlen; i++) {
        if (sendMsg->msg_iov[i].iov_len + tmpBytes < (size_t)retval) {
          tmpBytes += sendMsg->msg_iov[i].iov_len;
        } else {
          sendMsg->msg_iov[i].iov_len -= (retval - tmpBytes);
          sendMsg->msg_iov[i].iov_base =
            reinterpret_cast<char *>(sendMsg->msg_iov[i].iov_base) + static_cast<int>(retval) - tmpBytes;

          sendMsg->msg_iov = &sendMsg->msg_iov[i];
          sendMsg->msg_iovlen -= i;
          break;
        }
      }

      eagainCount = EAGAIN_RETRY;
    }
  }

  return totalLen - sendLen;
}

void TCPSocketOperate::Close(Connection *connection) {
  (void)close(connection->fd);
  connection->fd = -1;
}

// accept new conn event handle
void TCPSocketOperate::NewConnEventHandler(int fd, uint32_t events, void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);
  conn->connState = ConnectionState::CONNECTED;
  return;
}

void TCPSocketOperate::ConnEstablishedEventHandler(int fd, uint32_t events, void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);
  conn->connState = ConnectionState::CONNECTED;
  return;
}

int TCPSocketOperate::TraceRecvmsgErr(const int &recvRet, const int &fd, const uint32_t &recvLen,
                                      const uint32_t &hasrecvlen) const {
  if (recvRet == 0) {
    //    ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                  "tcp transport got EOF]fd:%d,recvlen:%u,hasrecvlen:%u,errno:%d", fd, recvLen, hasrecvlen,
    //                  errno);
    return -1;
  }

  if (ECONNRESET == errno || ECONNABORTED == errno || ENOTCONN == errno || EPIPE == errno) {
    //    ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                  "recv msg failed]fd:%d,recvlen:%u,hasrecvlen:%u,errno:%d", fd, recvLen, hasrecvlen, errno);
    return -1;
  }
  // call recv fun again with other errno
  //  ICTSBASE_LOG4(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
  //                "recv msg EAGAIN]fd:%d,recvlen:%u,hasrecvlen:%u,errno:%d", fd, recvLen, hasrecvlen, errno);
  return hasrecvlen;
}
}  // namespace mindspore

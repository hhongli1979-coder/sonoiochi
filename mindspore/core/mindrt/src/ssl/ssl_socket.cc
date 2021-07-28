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

#include "ssl/ssl_socket.h"
#include <map>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include "openssl/err.h"
#include "openssl/rand.h"
#include "openssl/ssl.h"
#include "openssl/x509v3.h"
#include "mindrt.hpp"
#include "ssl/openssl_wrapper.h"
#include "tcp/tcp_socket.h"

using std::string;

namespace mindspore {

constexpr int SSL_DO_HANDSHAKE_OK = 1;

constexpr int SSL_CHECK_BUF_LEN = 6;

constexpr int SSL_CHECK_LEN_MIN = 2;

constexpr char SSL2_CHECK_FIRST_BYTE = 0x80;
constexpr int SSL2_CHECK_FISRT_INDEX = 0;
constexpr int SSL2_CHECK_HELLO_INDEX = 2;

constexpr int SSL3_CHECK_HANDSHAKE_INDEX = 0;

constexpr int SSL3_CHECK_VERSION_INDEX = 1;

constexpr int SSL3_CHECK_HELLO_INDEX = 5;

int SSLSocketOperate::Pending(Connection *connection) { return SSL_pending(connection->ssl); }

int SSLSocketOperate::RecvPeek(Connection *connection, char *recvBuf, uint32_t recvLen) {
  return SSL_peek(connection->ssl, recvBuf, recvLen);
}

int SSLSocketOperate::Recv(Connection *connection, char *recvBuf, uint32_t totRecvLen, uint32_t &recvLen) {
  char *curRecvBuf = recvBuf;
  SSL *ssl = connection->ssl;
  recvLen = 0;
  while (recvLen != totRecvLen) {
    int retval = SSL_read(ssl, curRecvBuf, totRecvLen - recvLen);
    if (retval > 0) {
      recvLen += retval;
      if (recvLen == totRecvLen) {
        return totRecvLen;
      }

      curRecvBuf = reinterpret_cast<char *>(curRecvBuf) + retval;
    } else {
      if (retval < 0 && errno == EAGAIN) {
        return recvLen;
      }
      int err = SSL_get_error(ssl, retval);
      switch (err) {
        case SSL_ERROR_WANT_WRITE:
        case SSL_ERROR_WANT_READ:
          return recvLen;
        default:
          connection->errCode = err;
          //                    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "recv
          //                    fail]%s",
          //                                        "fd:%d,msglen:%u,recvlen:%u,retval:%d,sslerr:%d,errno:%d",
          //                                        SSL_get_fd(ssl), totRecvLen, recvLen, retval, err, errno);
          return -1;
      }
    }
  }

  return recvLen;
}

int SSLSocketOperate::Recvmsg(Connection *connection, struct msghdr *recvMsg, uint32_t totRecvLen) {
  uint32_t recvLen = 0;
  while (recvLen != totRecvLen) {
    int retval;
    SSL *ssl = connection->ssl;
    retval = SSL_read(ssl, recvMsg->msg_iov[0].iov_base, recvMsg->msg_iov[0].iov_len);
    if (retval > 0) {
      recvLen += retval;
      if (recvLen == totRecvLen) {
        recvMsg->msg_iovlen = 0;
        break;
      }

      if (recvMsg->msg_iov[0].iov_len > (size_t)retval) {
        recvMsg->msg_iov[0].iov_len -= retval;
        recvMsg->msg_iov[0].iov_base = reinterpret_cast<char *>(recvMsg->msg_iov[0].iov_base) + retval;

      } else {
        recvMsg->msg_iov = &recvMsg->msg_iov[1];
        recvMsg->msg_iovlen -= 1;
      }

    } else {
      if (retval < 0 && errno == EAGAIN) {
        return recvLen;
      }
      int err = SSL_get_error(ssl, retval);
      switch (err) {
        case SSL_ERROR_WANT_WRITE:
        case SSL_ERROR_WANT_READ:
          return recvLen;
        default:
          connection->errCode = err;
          //                    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "recv
          //                    fail]%s",
          //                                        "fd:%d,msglen:%u,recvLen:%u,retval:%d,sslerr:%d,errno:%d",
          //                                        SSL_get_fd(ssl), totRecvLen, recvLen, retval, err, errno);
          return -1;
      }
    }
  }

  return recvLen;
}

int SSLSocketOperate::SslSend(SSL *ssl, const void *buf, uint32_t &len) {
  while (len) {
    int retval;
    char *pTmpBuf = (char *)buf;
    retval = SSL_write(ssl, reinterpret_cast<const char *>(pTmpBuf), len);
    if (retval > 0) {
      len -= retval;
      pTmpBuf = pTmpBuf + retval;

    } else {
      if (retval < 0 && errno == EAGAIN) {
        return 0;
      }
      int err = SSL_get_error(ssl, retval);
      switch (err) {
        case SSL_ERROR_WANT_WRITE:
        case SSL_ERROR_WANT_READ:
          return 0;
        default:
          //                    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "send
          //                    fail]%s",
          //                                        "fd:%d,msglen:%u,sendlen:%u,retval:%d,sslerrno:%d,errno:%d",
          //                                        SSL_get_fd(ssl), msglen, len, retval, err, errno);
          return -1;
      }
    }
  }

  return 0;
}

int SSLSocketOperate::Sendmsg(Connection *connection, struct msghdr *sendMsg, uint32_t &sendLen) {
  uint32_t totalLen = sendLen;
  while (sendLen) {
    int retval;
    SSL *ssl = connection->ssl;
    retval = SSL_write(ssl, sendMsg->msg_iov[0].iov_base, sendMsg->msg_iov[0].iov_len);
    if (retval > 0) {
      sendLen -= retval;

      if (sendLen == 0) {
        sendMsg->msg_iovlen = 0;
        break;
      }

      if (sendMsg->msg_iov[0].iov_len > (size_t)retval) {
        sendMsg->msg_iov[0].iov_len -= retval;
        sendMsg->msg_iov[0].iov_base = reinterpret_cast<char *>(sendMsg->msg_iov[0].iov_base) + retval;

      } else {
        sendMsg->msg_iov = &sendMsg->msg_iov[1];
        sendMsg->msg_iovlen -= 1;
      }

    } else {
      if (retval < 0 && errno == EAGAIN) {
        return 0;
      }
      int err = SSL_get_error(ssl, retval);
      switch (err) {
        case SSL_ERROR_WANT_WRITE:
        case SSL_ERROR_WANT_READ:
          return 0;
        default:
          connection->errCode = err;
          //                    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "send
          //                    fail]%s",
          //                                        "fd:%d,msglen:%u,sendlen:%u,retval:%d,sslerr:%d,errno:%d",
          //                                        SSL_get_fd(ssl), totalLen, sendLen, retval, err, errno);
          return -1;
      }
    }
  }

  return totalLen - sendLen;
}

void SSLSocketOperate::Close(Connection *connection) {
  if (connection->ssl != nullptr) {
    (void)SSL_clear(connection->ssl);
    SSL_free(connection->ssl);
    connection->ssl = nullptr;
  }

  (void)close(connection->fd);

  connection->fd = -1;
}

void SSLSocketOperate::ConnHandShake(int fd, Connection *conn) {
  if (conn->connState == ConnectionState::CONNECTED) {
    return;
  }

  SSL *ssl = conn->ssl;
  int retval = SSL_do_handshake(ssl);
  if (retval == SSL_DO_HANDSHAKE_OK) {
//        ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "SSL Server HandShake SUCC]fd:%d",
//                      fd);
#if OPENSSL_VERSION_NUMBER < 0x10100000L
#ifdef SSL3_FLAGS_NO_RENEGOTIATE_CIPHERS
    if (ssl->s3) {
      ssl->s3->flags |= SSL3_FLAGS_NO_RENEGOTIATE_CIPHERS;
    }
#endif
#endif
    (void)conn->recvEvloop->ModifyFdEvent(fd, EPOLLIN | EPOLLHUP | EPOLLERR | EPOLLRDHUP);
    conn->connState = ConnectionState::CONNECTED;
    return;
  }

  int err = SSL_get_error(ssl, retval);
  if (err == SSL_ERROR_WANT_WRITE) {
    //        ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                      "SSL HandShake SSL_ERROR_WANT_WRITE]");
    (void)conn->recvEvloop->ModifyFdEvent(fd, EPOLLOUT | EPOLLHUP | EPOLLERR | EPOLLRDHUP);
  } else if (err == SSL_ERROR_WANT_READ) {
    //        ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                      "SSL HandShake SSL_ERROR_WANT_READ]");
    (void)conn->recvEvloop->ModifyFdEvent(fd, EPOLLIN | EPOLLHUP | EPOLLERR | EPOLLRDHUP);

  } else {
    if (LOG_CHECK_EVERY_N()) {
      //            ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "SSL HandShake]:%s",
      //                                "retval:%d,error:%d,errno:%d,fd:%d,to:%s", retval, err, errno, fd,
      //                                conn->to.c_str());
    } else {
      //            ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "SSL
      //            HandShake]:%s",
      //                                "retval:%d,error:%d,errno:%d,fd:%d,to:%s", retval, err, errno, fd,
      //                                conn->to.c_str());
    }

    conn->errCode = err;
    conn->connState = ConnectionState::DISCONNECTING;
  }
}

bool SSLSocketOperate::SSLCheck(int fd) const {
  unsigned char data[SSL_CHECK_BUF_LEN] = {0};

  ssize_t peekSize = recv(fd, data, SSL_CHECK_BUF_LEN, MSG_PEEK);

  bool isSSL = false;

  bool isSSL2 =
    ((data[SSL2_CHECK_FISRT_INDEX] & SSL2_CHECK_FIRST_BYTE) && data[SSL2_CHECK_HELLO_INDEX] == SSL2_MT_CLIENT_HELLO);

  bool isSSL3 =
    (data[SSL3_CHECK_HANDSHAKE_INDEX] == SSL3_RT_HANDSHAKE && data[SSL3_CHECK_VERSION_INDEX] == SSL3_VERSION_MAJOR &&
     data[SSL3_CHECK_HELLO_INDEX] == SSL3_MT_CLIENT_HELLO);

  if (peekSize >= SSL_CHECK_LEN_MIN && (isSSL2 || isSSL3)) {
    isSSL = true;
  }

  return isSSL;
}

// accept new conn event handle
void SSLSocketOperate::NewConnEventHandler(int fd, uint32_t events, void *context) {
  uint32_t error = events & (EPOLLERR | EPOLLHUP | EPOLLRDHUP);
  Connection *conn = reinterpret_cast<Connection *>(context);

  if (error) {
    //        ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                      "epoll return with error]fd:%d,error:%u", fd, error);
    conn->connState = ConnectionState::DISCONNECTING;
    return;
  }

  if (conn->ssl == nullptr && openssl::IsSslSupportDowngrade()) {
    if (!SSLCheck(fd)) {
      delete conn->socketOperate;
      conn->socketOperate = new (std::nothrow) TCPSocketOperate();
      // BUS_OOM_EXIT(conn->socketOperate);
      //  ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "downgrade succ]fd:%d", fd);
      conn->connState = ConnectionState::CONNECTED;
      return;
    }
  }

  if (conn->ssl == nullptr) {
    auto ssl = SSL_new((openssl::SslCtx(false)));
    if (ssl == nullptr) {
      // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "SSL_new fail]fd:%d", fd);
      conn->connState = ConnectionState::DISCONNECTING;
      return;
    }

    (void)SSL_set_fd(ssl, fd);
    SSL_set_accept_state(ssl);
    conn->ssl = ssl;
  }

  ConnHandShake(fd, conn);

  return;
}

void SSLSocketOperate::ConnEstablishedEventHandler(int fd, uint32_t events, void *context) {
  uint32_t error = events & (EPOLLERR | EPOLLHUP | EPOLLRDHUP);
  Connection *conn = reinterpret_cast<Connection *>(context);
  SSL *ssl = reinterpret_cast<SSL *>(conn->ssl);

  if (error) {
    //    ICTSBASE_LOG2(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "epoll return with
    //    error]fd:%d,error:%u",
    //                  fd, error);
    conn->connState = ConnectionState::DISCONNECTING;
    return;
  }

  if (ssl == nullptr) {
    ssl = SSL_new(openssl::SslCtx(true));
    if (ssl == nullptr) {
      // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "SSL_new fail]fd:%d", fd);
      conn->connState = ConnectionState::DISCONNECTING;
      return;
    }

    (void)SSL_set_fd(ssl, fd);
    SSL_set_connect_state(ssl);

    conn->ssl = ssl;
  }
  ConnHandShake(fd, conn);
  return;
}
}  // namespace mindspore

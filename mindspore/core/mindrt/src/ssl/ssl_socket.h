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

#ifndef __SSL_SOCKET_OPETATION_HPP__
#define __SSL_SOCKET_OPETATION_HPP__
#include <string>
#include "openssl/err.h"
#include "openssl/ssl.h"
#include "iomgr/linkmgr.h"
#include "iomgr/socket_operate.h"

namespace mindspore {

class SSLSocketOperate : public SocketOperate {
 public:
  int Pending(Connection *connection) override;
  int RecvPeek(Connection *connection, char *recvBuf, uint32_t recvLen) override;
  int Recv(Connection *connection, char *recvBuf, uint32_t totRecvLen, uint32_t &recvLen) override;
  int Recvmsg(Connection *connection, struct msghdr *recvMsg, uint32_t recvLen) override;

  int Sendmsg(Connection *connection, struct msghdr *sendMsg, uint32_t &sendLen) override;
  void Close(Connection *connection) override;

  void NewConnEventHandler(int fd, uint32_t events, void *context) override;
  void ConnEstablishedEventHandler(int fd, uint32_t events, void *context) override;
  static int SslSend(SSL *ssl, const void *buf, uint32_t &len);

 private:
  bool SSLCheck(int fd) const;
  void ConnHandShake(int fd, Connection *conn);
};

}  // namespace mindspore
#endif

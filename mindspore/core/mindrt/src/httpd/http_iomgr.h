/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http iomgr
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef __HTTP_IOMGR_H__
#define __HTTP_IOMGR_H__

#include <deque>
#include <memory>
#include <string>
#include <thread>
#include "httpd/http.h"
#include "actor/aid.h"
#include "actor/iomgr.h"
#include "actor/msg.h"
#include "async/option.h"
#include "tcp/tcpmgr.h"

namespace mindspore {
class Connection;  // forward declaration

namespace iomgrUtil {
int RecvHttpReq(Connection *connection, IOMgr::MsgHandler msgHandler);
int RecvHttpReq(Connection *connection, IOMgr::MsgHandler msgHandler, uint32_t size);
int RecvHttpRsp(Connection *conn, IOMgr::MsgHandler msgHandler);
}  // namespace iomgrUtil

class HttpIOMgr {
 public:
  static bool CheckHttpCon(int conSeq);

  static void EnableHttp();

  static void ErrorCallback(void *context);

  static void SetEventCb(Connection *connection);

  static void HandleRequest(http::Request *request, Connection *connection, IOMgr::MsgHandler msgHandler);

 private:
  static void DeleteHttpProxy(int conSeq);
  static void HandleKMsgRequest(http::Request *request, Connection *connection, IOMgr::MsgHandler msgHandler);

  static void HandleDefaultRequest(http::Request *request, Connection *connection, IOMgr::MsgHandler msgHandler);

  static mindspore::AID ParseHttpUrl(http::Request *request);
  static void ParseKMsgUrl(const std::string &urlPath, std::string &kmsgActorName, std::string &kmsgTypeName);
  static int AllocateConnId();
};
}  // namespace mindspore
#endif

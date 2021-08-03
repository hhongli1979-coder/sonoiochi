/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http client
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef __LITEBUS_HTTPCLIENT_H__
#define __LITEBUS_HTTPCLIENT_H__

#include <map>
#include <string>

#include "actor/msg.h"
#include "httpd/http.h"
#include "iomgr/linkmgr.h"

namespace mindspore {

// Forward declaration
class EvLoop;

namespace http {

namespace clientUtil {
void CloseConnection(int conSeq);
}
class HttpClient {
 public:
  explicit HttpClient();
  virtual ~HttpClient();

  // Create http connection for persistent request
  Future<int> Connect(const mindspore::http::URL &url);

  Future<bool> LaunchRequest(const mindspore::http::Request &request, const int &conSequence);

  // Disconnect http connection
  Future<bool> Disconnect(int conSeq);

  // Start event pool
  bool Initialize();

  static HttpClient *GetInstance() {
    static HttpClient single;
    return &single;
  }

 private:
  static int RecvRsp(Connection *connection, uint32_t size);
  static void RecvMsg(struct bufferevent *bev, void *ctx);
  static void EventCallBack(void *context);
  static void WriteCallBack(void *context);
  static void ReadCallBack(void *context);

  void WriteMsgToBuf(MessageBase *msg, const Request &request);
  int AllocateConnId();
  Connection *CreateHttpConnection(const std::string &fromUrl, const std::string &toUrl, const std::string urlScheme,
                                   EvLoop *connLoop);

  EvLoop *g_evloop = nullptr;

  // The key is connection sequence number, and the value is connection object, only use for
  // keep-alive request
  static std::map<int, Connection *> g_connections;
  friend void clientUtil::CloseConnection(int conSeq);
};

}  // namespace http
}  // namespace mindspore

#endif

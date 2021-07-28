/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http client
 * Author: z00356612
 * Create: 2019-1-2
 */

#include <list>
#include <memory>
#include <string>

#include <cerrno>
#include <cstdio>
#include <cstring>

#include "evloop/evloop.h"
#include "iomgr/evbufmgr.h"
#include "iomgr/linkmgr.h"
#include "tcp/tcpmgr.h"

#include "tcp/tcp_socket.h"
#ifdef SSL_ENABLED
#include "ssl/openssl_wrapper.h"

#include "ssl/ssl_socket.h"
#endif

#include "httpd/http.h"
#include "httpd/http_client.h"
#include "httpd/http_connect.h"
#include "httpd/http_decoder.h"

#include "async/uuid_generator.h"
#include "actor/log.h"
#include "mindrt.hpp"
#include "securec/include/securec.h"

using namespace std;
using namespace mindspore;
using mindspore::http::HeaderMap;
using mindspore::http::OK;
using mindspore::http::Request;
using mindspore::http::Response;
using mindspore::http::URL;

constexpr auto MAX_RECVRSP_COUNT = 3;
namespace mindspore {
namespace http {

std::map<int, Connection *> HttpClient::g_connections;

namespace clientUtil {

void CloseConnection(int conSeq) {
  auto conIter = HttpClient::g_connections.find(conSeq);
  if (conIter == HttpClient::g_connections.end()) {
    return;
  }

  Connection *conn = HttpClient::g_connections[conSeq];

  if (conn == nullptr) {
    return;
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Close connection]%s",
  //                      "conSeq=%d,fd=%d,to=%s", conn->sequence, conn->fd, conn->to.c_str());
  if (conn->recvEvloop != nullptr) {
    conn->recvEvloop->DelFdEvent(conn->fd);
  }

  if ((!conn->to.empty()) && (conn->recvMsgBase != nullptr)) {
    delete conn->recvMsgBase;
    conn->recvMsgBase = nullptr;
  }

  if (conn->sendTotalLen != 0 && conn->sendMsgBase != nullptr) {
    delete conn->sendMsgBase;
    conn->sendMsgBase = nullptr;
  }

  MessageBase *tmpmsg = nullptr;
  while (!conn->sendQueue.empty()) {
    tmpmsg = conn->sendQueue.front();
    conn->sendQueue.pop();
    delete tmpmsg;
    tmpmsg = nullptr;
  }

  if (conn->socketOperate != nullptr) {
    conn->socketOperate->Close(conn);
    delete conn->socketOperate;
    conn->socketOperate = nullptr;
  }

  // free decoder
  if (conn->decoder != nullptr) {
    ResponseDecoder *responseDecoder = reinterpret_cast<ResponseDecoder *>(conn->decoder);
    delete responseDecoder;
    conn->decoder = nullptr;
  }

  if (conn->sendMetrics != nullptr) {
    delete conn->sendMetrics;
    conn->sendMetrics = nullptr;
  }

  // free g_connections
  delete conn;
  conn = nullptr;
  HttpClient::g_connections.erase(conSeq);

  return;
}

}  // namespace clientUtil
HttpClient::HttpClient() {}

HttpClient::~HttpClient() {
  try {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Http client is destroying.");

    if (g_evloop != nullptr) {
      g_evloop->Finish();

      delete g_evloop;
      g_evloop = nullptr;
    }
  } catch (...) {
  }
}

bool HttpClient::Initialize() {
  g_evloop = new (std::nothrow) EvLoop();
  if (g_evloop == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "New evLoop failed.");
    return false;
  }

  bool ok = g_evloop->Init(HTTP_CLIENT_EVLOOP_THREADNAME);
  if (!ok) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "EvLoop init failed.");
    delete g_evloop;
    g_evloop = nullptr;
    return false;
  }
  return true;
}

int HttpClient::RecvRsp(Connection *connection, uint32_t size) {
  int conSeq = connection->sequence;
  int retval;
  uint32_t avail;

  char *buf = nullptr;
  if (size > 0) {
    buf = new (std::nothrow) char[size];
    // BUS_OOM_EXIT(buf);
  } else {
    return -1;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, size, 0, size);
  retval = connection->socketOperate->Recv(connection, buf, size, avail);
  if (retval < 0) {
    connection->connState = ConnectionState::DISCONNECTING;
  }

  // decode response
  ResponseDecoder *decoder = reinterpret_cast<ResponseDecoder *>(connection->decoder);
  bool flgEOF = retval < 0;
  deque<Response *> responses = decoder->Decode((const char *)buf, avail, flgEOF);

  delete[] buf;

  if (!responses.empty()) {
    // handle response
    for (unsigned i = 0; i < responses.size(); i++) {
      HttpConnect::ResponseCompletedCallback(conSeq, responses[i]);
    }
    responses.clear();
  }

  if (decoder->Failed() || connection->connState == ConnectionState::DISCONNECTING) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Decode error]%s",
    //    "conSeq:%d",
    //                        conSeq);
    HttpConnect::ConnectClosedCallback(conSeq, CONNECTION_RESET_BY_PEER);
    connection->connState = ConnectionState::DISCONNECTING;
    return -1;
  }

  return avail;
}

void HttpClient::ReadCallBack(void *context) {
  if (context == nullptr) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Ctx is null.");
    return;
  }

  Connection *connection = nullptr;
  connection = reinterpret_cast<Connection *>(context);
  int retval;
  int count = 0;
  connection->recvMsgType = ParseType::KHTTP_RSP;

  do {
    retval = RecvRsp(connection, RECV_BUFFER_SIZE);
    if (retval < 0) {
      return;
    }

    retval = connection->socketOperate->Pending(connection);
    if (retval > 0) {
      retval = RecvRsp(connection, (uint32_t)retval);
      if (retval < 0) {
        return;
      }
    }
    ++count;
  } while (retval > 0 && count < MAX_RECVRSP_COUNT);

  return;
}

void HttpClient::EventCallBack(void *context) {
  Connection *connection = reinterpret_cast<Connection *>(context);

  if (connection->connState == ConnectionState::CONNECTED) {
    tcpUtil::ConnectionSend(connection);
  } else if (connection->connState == ConnectionState::DISCONNECTING) {
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                  "Http eventcallback, disconnected]errno:%d", connection->errCode);
    HttpConnect::ConnectClosedCallback(connection->sequence, connection->errCode);
    clientUtil::CloseConnection(connection->sequence);
  }
}

void HttpClient::WriteCallBack(void *context) {
  Connection *conn = reinterpret_cast<Connection *>(context);
  if (conn->connState == ConnectionState::CONNECTED) {
    tcpUtil::ConnectionSend(conn);
  }
}

int HttpClient::AllocateConnId() {
  bool idConflict = true;
  int id = 0;
  for (int i = 0; i < MAX_CON_NUM; i++) {
    id = mindspore::localid_generator::GenHttpClientConnId();
    auto conIter = HttpClient::g_connections.find(id);
    if (conIter == HttpClient::g_connections.end()) {
      idConflict = false;
      break;
    }
  }
  return idConflict ? 0 : id;
}

void HttpClient::WriteMsgToBuf(MessageBase *msg, const Request &request) {
  std::ostringstream out;

  // add method
  string pathUrl = request.url.path;
  if (request.url.path.find("/") == 0) {
    pathUrl = request.url.path.substr(1);
  }
  out << request.method << " /" << pathUrl;

  // add query
  if (!request.url.query.empty()) {
    vector<string> queryList;
    for (const auto &queryItem : request.url.query) {
      queryList.push_back(queryItem.first + "=" + queryItem.second);
    }

    if (queryList.size() >= 1) {
      out << "?" << queryList[0];
    }

    for (size_t i = 1; i < queryList.size(); i++) {
      out << "&" << queryList[i];
    }
  }

  out << " HTTP/1.1\r\n";

  // add header
  HeaderMap headerMap = request.headers;

  // tell the server to close or persist connection
  auto conItem = headerMap.find("Connection");
  if (headerMap.end() == conItem) {
    if (!request.keepAlive) {
      headerMap["Connection"] = "close";
    } else {
      headerMap["Connection"] = "keep-alive";
    }
  }

  // NOTE : By default send http request with Content-Length
  headerMap["Content-Length"] = std::to_string(request.body.length());

  // By default add Host in header
  auto HostItem = headerMap.find("Host");
  if (headerMap.end() == HostItem) {
    headerMap["Host"] = request.url.ip.Get();
  }

  for (const auto &headerItem : headerMap) {
    out << headerItem.first << ": " << headerItem.second << "\r\n";
  }

  out << "\r\n";
  out << request.body;

  msg->body = out.str();

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
  //                      "Encode msg]request url,body size: %s", "url:%s,size:%zd", request.url.path.c_str(),
  //                      request.body.size());
  return;
}

Future<bool> HttpClient::LaunchRequest(const http::Request &request, const int &conSequence) {
  // Hold a promise for each request
  Promise<bool> promise;
  Future<bool> response = promise.GetFuture();
  MessageBase *msg = new (std::nothrow) MessageBase(MessageBase::Type::KHTTP);
  // BUS_OOM_EXIT(msg);

  WriteMsgToBuf(msg, request);

  // Send http request in g_evloop
  g_evloop->AddFuncToEvLoop([promise, msg, conSequence] {
    // check connection
    auto conItem = g_connections.find(conSequence);
    if (g_connections.end() == conItem) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
      //                          "Couldn't find the connection,please create it first]%s", "conSeq:%d", conSequence);
      promise.SetFailed(CONNECTION_REFUSED);
      auto *ptr = msg;
      delete ptr;
      ptr = nullptr;

      return;
    }

    Connection *connection = g_connections[conSequence];

    // send message
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                        "Send message on a exist connection]%s", "conSeq=%d,fd=%d,to=%s", connection->sequence,
    //                        connection->fd, connection->to.c_str());

    connection->sendQueue.emplace(msg);

    if (connection->connState == ConnectionState::CONNECTED) {
      tcpUtil::ConnectionSend(connection);
    }

    promise.SetValue(true);

    return;
  });

  return response;
}

Connection *HttpClient::CreateHttpConnection(const std::string &fromUrl, const std::string &toUrl,
                                             const std::string urlScheme, EvLoop *connLoop) {
  int id = AllocateConnId();
  if (id == 0) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Allocate connect id fail");
    return nullptr;
  }

  // create a new connection
  Connection *connection = nullptr;
  connection = new (std::nothrow) Connection();
  if (connection == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Malloc HttpConnection fail");
    return nullptr;
  }

  connection->from = fromUrl;
  connection->to = toUrl;
  connection->recvMsgBase = nullptr;
  connection->sequence = id;
  connection->sendEvloop = connLoop;
  connection->recvEvloop = connLoop;

// Make sure the scheme field is either http or https.
#ifdef SSL_ENABLED
  if (urlScheme == HTTPS_SCHEME) {
    connection->socketOperate = new (std::nothrow) SSLSocketOperate();
  } else {
    connection->socketOperate = new (std::nothrow) TCPSocketOperate();
  }
#else
  connection->socketOperate = new (std::nothrow) TCPSocketOperate();
#endif

  // BUS_OOM_EXIT(connection->socketOperate);
  connection->decoder = new (std::nothrow) ResponseDecoder();
  MINDRT_EXIT(connection->decoder);

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Create a new connection]%s",
  //                      "conSeq:%d,fd:%d,to:%s", connection->sequence, connection->fd, toUrl.c_str());
  return connection;
}

Future<int> HttpClient::Connect(const mindspore::http::URL &url) {
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Make connection]%s",
  //                      "ip:%s,port:%d", url.ip.Get().c_str(), url.port.Get());

  // Hold a promise for each connection
  Promise<int> promise;
  Future<int> result = promise.GetFuture();

  std::string ip = url.ip.Get();
  uint16_t port = url.port.Get();
  std::string urlScheme = url.scheme.Get();
  string toUrl = ip + ":" + std::to_string(port);
  // NOTE : use litebus http url instead
  string fromUrl = GetMindrtAddress().ip + std::to_string(GetMindrtAddress().port);
  // Make connection in g_evloop
  g_evloop->AddFuncToEvLoop([promise, fromUrl, urlScheme, toUrl, this] {
    const int retCode = 0;
    if (g_connections.size() == MAX_CON_NUM) {
      //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Connection meets the maximum.");
      promise.SetValue(retCode - CONNECTION_MEET_MAXIMUN);
      return;
    }
    Connection *connection = CreateHttpConnection(fromUrl, toUrl, urlScheme, this->g_evloop);
    if (connection == nullptr) {
      promise.SetValue(retCode - MEMORY_ALLOCATION_FAILED);
      return;
    }
    // NOTE : we must save connection before doing connect
    g_connections[connection->sequence] = connection;
    // do connect
    int conState = tcpUtil::DoConnect(toUrl, connection, HttpClient::EventCallBack, HttpClient::WriteCallBack,
                                      HttpClient::ReadCallBack);
    if (conState < 0) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
      //                          "Connection fail and send fail]%s", "conSeq:%d,fd:%d,toUrl:%s,errno:%d",
      //                          connection->sequence, connection->fd, toUrl.c_str(), errno);
      promise.SetValue(retCode - CONNECTION_REFUSED);
      clientUtil::CloseConnection(connection->sequence);
      return;
    }
    promise.SetValue(connection->sequence);
    return;
  });
  return result;
}

Future<bool> HttpClient::Disconnect(int conSeq) {
  Promise<bool> promise;
  Future<bool> result = promise.GetFuture();

  g_evloop->AddFuncToEvLoop([conSeq, promise] {
    auto conItem = g_connections.find(conSeq);
    if (g_connections.end() == conItem) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
      //                          "Couldn't find the connection,it may be closed]%s", "conSeq:%d", conSeq);

      promise.SetValue(true);
      return;
    }

    clientUtil::CloseConnection(conSeq);
    promise.SetValue(true);
    return;
  });
  return result;
}

}  // namespace http
}  // namespace mindspore

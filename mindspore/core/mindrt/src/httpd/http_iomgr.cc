/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http iomgr
 * Author: z00356612
 * Create: 2019-1-2
 */

#include <deque>
#include <cerrno>
#include "securec/include/securec.h"
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>

#include "actor/actor.h"
#include "actor/actormgr.h"
#include "async/async.h"
#include "async/uuid_generator.h"
#include "async/option.h"
#include "httpd/http.h"
#include "httpd/http_iomgr.h"
#ifdef SSL_ENABLED
#include "ssl/openssl_wrapper.h"
#include "ssl/ssl_socket.h"
#endif
#include "httpd/http_decoder.h"
#include "httpd/http_pipeline_proxy.h"
#include "httpd/http_sysmgr.h"
#include "mindrt.hpp"
#include "tcp/tcpmgr.h"
#include "utils/string_utils.h"
#include "utils/os_utils.h"

using namespace std;
using namespace mindspore;
using mindspore::http::Request;

using namespace std;
using std::placeholders::_1;
using namespace mindspore;
using mindspore::http::HttpPipelineProxy;
using mindspore::http::Request;
using mindspore::http::Response;
using mindspore::http::ResponseCode;
using mindspore::http::URL;

using namespace std;

// HTTP proxies.
map<int, shared_ptr<http::HttpPipelineProxy>> g_httpProxies;

namespace mindspore {
const std::string SYSMGR_ACTOR_NAME = "SysManager";
const std::string HTTP_PIPELINE_PROXY_NAME = "HTTP_PIPELINE_PROXY";
const std::string HTTP_URL_DELIMITER = "/";

namespace iomgrUtil {
int RecvHttpReq(Connection *connection, IOMgr::MsgHandler msgHandler) {
  int retval;

  retval = RecvHttpReq(connection, msgHandler, RECV_BUFFER_SIZE);
  if (retval < 0) {
    return retval;
  }

  retval = connection->socketOperate->Pending(connection);
  if (retval > 0) {
    retval = RecvHttpReq(connection, msgHandler, (uint32_t)retval);
  }

  return retval;
}

int RecvHttpReq(Connection *connection, IOMgr::MsgHandler msgHandler, uint32_t size) {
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

  if (avail == 0) {
    delete[] buf;
    return retval;
  }

  // TODD : check decoder returns
  RequestDecoder *decoder = nullptr;
  decoder = reinterpret_cast<RequestDecoder *>(connection->decoder);
  if (decoder == nullptr) {
    HttpIOMgr::SetEventCb(connection);
    decoder = new (std::nothrow) RequestDecoder();
    // BUS_OOM_EXIT(decoder);
    connection->decoder = decoder;
  }

  deque<Request *> requests = decoder->Decode((const char *)buf, avail);

  delete[] buf;

  if (!requests.empty()) {
    // handle request
    for (unsigned i = 0; i < requests.size(); i++) {
      requests[i]->client = Option<std::string>(connection->peer);
      HttpIOMgr::HandleRequest(requests[i], connection, msgHandler);
    }
    requests.clear();
  }

  if (decoder->Failed() || connection->connState == ConnectionState::DISCONNECTING || connection->meetMaxClients ||
      connection->parseFailed) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                        "Failed to decode data while receiving]%s", "fd=%d, conSeq=%d, meetMax=%d,
    //                        parseFailed=%d", connection->fd, connection->sequence, connection->meetMaxClients,
    //                        connection->parseFailed);
    connection->connState = ConnectionState::DISCONNECTING;
    return -1;
  }

  return avail;
}

int RecvHttpRsp(Connection *conn, IOMgr::MsgHandler msgHandler) {
  int retval;
  uint32_t avail;
  uint32_t size = RECV_BUFFER_SIZE;
  char *buf = new (std::nothrow) char[size];
  // BUS_OOM_EXIT(buf);
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, size, 0, size);
  retval = conn->socketOperate->Recv(conn, buf, size, avail);
  if (retval < 0) {
    conn->connState = ConnectionState::DISCONNECTING;
    delete[] buf;
    return -1;
  }
  delete[] buf;

  return 0;
}

}  // namespace iomgrUtil

int HttpIOMgr::AllocateConnId() {
  if (g_httpProxies.size() == MAX_CON_NUM) {
    return 0;
  }

  bool idConflict = true;
  int id = 0;
  for (int i = 0; i < MAX_CON_NUM; i++) {
    id = localid_generator::GenHttpServerConnId();
    auto proxyIter = g_httpProxies.find(id);
    if (proxyIter == g_httpProxies.end()) {
      idConflict = false;
      break;
    }
  }
  return idConflict ? 0 : id;
}

void HttpIOMgr::ErrorCallback(void *context) {
  if (context == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "ctx is null.");
    return;
  }
  Connection *connection = reinterpret_cast<Connection *>(context);
  if (connection->connState != ConnectionState::CONNECTED) {
    DeleteHttpProxy(connection->sequence);

    // NOTE : close decoder
    if (connection->decoder != nullptr) {
      RequestDecoder *requestDecoder = reinterpret_cast<RequestDecoder *>(connection->decoder);
      delete requestDecoder;
      connection->decoder = nullptr;
    }
    ConnectionUtil::CloseConnection(connection);
  }
}

void HttpIOMgr::ParseKMsgUrl(const std::string &urlPath, std::string &kmsgActorName, std::string &kmsgTypeName) {
  // find actor name ,begin with the first '/', end with the second '/'
  size_t actorNameEndIndex = urlPath.find('/', HTTP_URL_DELIMITER.size());

  if (actorNameEndIndex != string::npos) {
    // as : /***/, it means actor name is not null
    kmsgActorName = urlPath.substr(HTTP_URL_DELIMITER.size(), actorNameEndIndex - HTTP_URL_DELIMITER.size());
    kmsgTypeName = urlPath.substr(actorNameEndIndex + HTTP_URL_DELIMITER.size());
  } else {
    // as : /***, it means actor name is null
    kmsgTypeName = urlPath.substr(HTTP_URL_DELIMITER.size());
  }
}

void HttpIOMgr::HandleKMsgRequest(http::Request *request, Connection *connection, IOMgr::MsgHandler msgHandler) {
  if (connection->parseFailed) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Drop http message with
    //    url=%s",
    //                        "%s", request->url.path.c_str());
    return;
  }
  string &urlPath = request->url.path;

  if (urlPath.size() <= HTTP_URL_DELIMITER.size() || !strings::StartsWithPrefix(urlPath, "/")) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                        "receive http message with invalid url=%s", "%s", urlPath.c_str());
    connection->parseFailed = true;
    return;
  }

  // parse actor name and msg name
  string kmsgActorName = std::string();
  string kmsgTypeName = std::string();
  ParseKMsgUrl(urlPath, kmsgActorName, kmsgTypeName);

  // parse from
  std::string from = std::string();
  auto iterLibprocess = request->headers.find("Libprocess-From");
  if (request->headers.end() != iterLibprocess) {
    // NOTE : from = request->headers["Libprocess-From"];
    from = iterLibprocess->second;
  }

  auto iterLitebus = request->headers.find("Litebus-From");
  if (request->headers.end() != iterLitebus) {
    // NOTE : from = AID(request->headers["Litebus-From"]);
    from = iterLitebus->second;
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
  //                      "receive message {from, to, toMsgName}=%s", "{%s, %s, %s}", from.c_str(),
  //                      kmsgActorName.c_str(), kmsgTypeName.c_str());

  // NOTE : AID to(kmsgActorName.c_str());
  std::unique_ptr<MessageBase> message(new MessageBase(AID(from), AID(kmsgActorName), std::move(kmsgTypeName),
                                                       std::move(request->body), MessageBase::Type::KMSG));

  bool validAid = message->from.OK();
  if (kmsgActorName.empty() || kmsgActorName == HTTP_URL_DELIMITER || !validAid) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                        "receive http message with invalid url]%s", "url:%s,from:%s,to:%s", urlPath.c_str(),
    //                        std::string(message->from).c_str(), std::string(message->to).c_str());
    connection->parseFailed = true;
    return;
  }

  if (msgHandler != nullptr) {
    msgHandler(std::move(message));
  }
}

AID HttpIOMgr::ParseHttpUrl(http::Request *request) {
  AID receiver;
  receiver.SetUrl(ActorMgr::GetActorMgrRef()->GetUrl("tcp").c_str());
  string delegate = ActorMgr::GetActorMgrRef()->GetDelegate();
  vector<string> tokens = strings::Tokenize(request->url.path, "/");

  if (!delegate.empty() &&
      !((tokens.size() > 0) && (ActorMgr::GetActorMgrRef()->GetActor(AID(tokens[0])) != nullptr))) {
    receiver.SetName(delegate);
    request->url.path = (tokens.size() > 0) ? ("/" + delegate + request->url.path) : ("/" + delegate);
  } else {
    if (tokens.size() == 0) {
      receiver.SetName("");
    } else {
      receiver.SetName(tokens[0]);
    }
  }
  return receiver;
}

void HttpIOMgr::HandleDefaultRequest(http::Request *request, Connection *connection, IOMgr::MsgHandler msgHandler) {
  // NOTE : handle http request here
  // We treat this message as a common http request.
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "receive http message with
  //  url=%s",
  //                      "%s", request->url.path.c_str());
  if (connection->meetMaxClients) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Drop http message with
    //    url=%s",
    //                        "%s", request->url.path.c_str());
    return;
  }
  AID receiver = ParseHttpUrl(request);
  unique_ptr<Promise<Response>> promise(new (std::nothrow) Promise<Response>());
  // BUS_OOM_EXIT(promise);
  // NOTE: We handle http response one by one to support HTTP/1.1
  // pipeline.
  shared_ptr<HttpPipelineProxy> httpPipelineProxy;
  if (g_httpProxies.find(connection->sequence) != g_httpProxies.end()) {
    httpPipelineProxy = g_httpProxies[connection->sequence];
  } else {
    int id = AllocateConnId();
    if (id == 0) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Failed to allocate
      //      id]%s",
      //                          "fd=%d, pipeline size=%zd", connection->fd, g_httpProxies.size());
      connection->meetMaxClients = true;
      return;
    }
    connection->sequence = id;
    string proxyActorName = HTTP_PIPELINE_PROXY_NAME + +"(" + to_string(connection->sequence) + ")";
    httpPipelineProxy.reset(new (std::nothrow) HttpPipelineProxy(proxyActorName, connection, connection->sequence));
    //  BUS_OOM_EXIT(httpPipelineProxy);
    (void)Spawn(httpPipelineProxy);
    g_httpProxies[connection->sequence] = httpPipelineProxy;
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                        "create a new http pipeline proxy]%s", "fd=%d, conSeq=%d", connection->fd,
    //                        connection->sequence);
  }

  if (ActorMgr::GetActorMgrRef()->GetActor(receiver) == nullptr) {
    // actor does not exist, return 404
    Async(httpPipelineProxy->GetAID(), &HttpPipelineProxy::Process, *request, Future<Response>(http::NotFound()));
    return;
  }

  Async(httpPipelineProxy->GetAID(), &HttpPipelineProxy::Process, *request, promise->GetFuture());

  std::unique_ptr<http::HttpMessage> httpMessage(new (std::nothrow) http::HttpMessage(
    *request, std::move(promise), AID(), receiver, request->url.path, MessageBase::Type::KHTTP));
  // BUS_OOM_EXIT(httpMessage);
  if (msgHandler != nullptr) {
    msgHandler(std::move(httpMessage));
  }
}

void HttpIOMgr::HandleRequest(http::Request *request, Connection *connection, IOMgr::MsgHandler msgHandler) {
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "url,method,client,body size:
  //  %s",
  //                      "u:%s,m:%s,c:%s,s:%zd", request->url.path.c_str(), request->method.c_str(),
  //                      request->client.Get().c_str(), request->body.size());

  // NOTE : we need delete request ptr here
  bool isKMsg = false;
  if ((request->headers.find("Libprocess-From") != request->headers.end()) ||
      (request->headers.find("Litebus-From") != request->headers.end())) {
    isKMsg = true;
  }

  if (isKMsg) {
    HandleKMsgRequest(request, connection, msgHandler);
  } else {
    HandleDefaultRequest(request, connection, msgHandler);
  }
  delete request;
}

void HttpIOMgr::DeleteHttpProxy(int conSeq) {
  map<int, shared_ptr<HttpPipelineProxy>>::iterator key = g_httpProxies.find(conSeq);
  if (key != g_httpProxies.end()) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "remove proxy]%s",
    //    "conSeq=%d",
    //                        conSeq);
    AID aid = g_httpProxies[conSeq]->GetAID();
    g_httpProxies.erase(key);
    Terminate(aid);
  }
}

bool HttpIOMgr::CheckHttpCon(int conSeq) {
  map<int, shared_ptr<HttpPipelineProxy>>::iterator key = g_httpProxies.find(conSeq);
  if (key != g_httpProxies.end()) {
    return true;
  }
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "proxy removed]%s",
  //  "conSeq=%d",
  //                      conSeq);
  return false;
}

void HttpIOMgr::EnableHttp() {
  TCPMgr::RegisterRecvHttpCallBack(iomgrUtil::RecvHttpReq, iomgrUtil::RecvHttpRsp, CheckHttpCon);
  mindspore::Spawn(std::make_shared<http::HttpSysMgr>(SYSMGR_ACTOR_NAME));
}

void HttpIOMgr::SetEventCb(Connection *conn) {
  conn->eventCallBack = HttpIOMgr::ErrorCallback;
  return;
}

}  // namespace mindspore

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http connect
 * Author: z00356612
 * Create: 2019-1-2
 */

#include "httpd/http_connect.h"
#include "httpd/http_client.h"

#include "actor/actor.h"
#include "actor/actormgr.h"
#include "actor/log.h"
#include "async/defer.h"
#include "async/asyncafter.h"
#include "async/future.h"
#include "async/option.h"
#include "mindrt.hpp"
#include "utils/os_utils.h"
#include "securec/include/securec.h"

#include <list>

const std::string CONNECT_PREFIX = "CONNECT_";
uint64_t g_requestTimeout = 90000;

using std::placeholders::_1;

using mindspore::ActorBase;
using mindspore::AID;
using mindspore::AsyncAfter;
using mindspore::Defer;
using mindspore::Future;
using mindspore::Option;
using mindspore::Promise;
using mindspore::Timer;

namespace mindspore {
namespace http {

using Pipeline = std::queue<std::shared_ptr<mindspore::Promise<mindspore::http::Response>>>;

// We spawn 'HttpConnectionActor' as an manager actor to handle user's http request
class HttpConnectionActor : public ActorBase {
 public:
  ~HttpConnectionActor() {
    delete pipeline;
    pipeline = nullptr;
  }

  HttpConnectionActor(const HttpConnectionActor &) = delete;
  HttpConnectionActor &operator=(const HttpConnectionActor &) = delete;

  explicit HttpConnectionActor(const int conSeq, const URL &url)
      : ActorBase(CONNECT_PREFIX + std::to_string(conSeq)),
        connectSeq(conSeq),
        pipeline(new (std::nothrow) Pipeline()),
        connectUrl(url),
        timeOut(false),
        responseTimer(Timer()) {
    // BUS_OOM_EXIT(pipeline);
  }

  Future<Response> LaunchRequest(const Request &request, const bool &timeOutFlag) {
    if (!CompareUrlDomain(request.url, connectUrl)) {
      return Future<Response>(MindrtStatus(INVALID_REQUEST));
    }

    if (pipeline == nullptr) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
      //                          "Connection has been closed,conSeq=%s", "%d", connectSeq);
      return Future<Response>(Response(static_cast<ResponseCode>((CONNECTION_REFUSED))));
    }

    if (disconnection.GetFuture().IsOK()) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
      //                          "Connection is closing,conSeq=%s", "%d", connectSeq);
      return Future<Response>(Response(static_cast<ResponseCode>((CONNECTION_REFUSED))));
    }

    if (SendResult.GetFuture().IsError()) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
      //                          "Launch request failed before,conSeq=%s", "%d", connectSeq);
      return Future<Response>(Response(static_cast<ResponseCode>((CONNECTION_REFUSED))));
    }

    timeOut = timeOutFlag;

    // NOTE : we must push promise into pipeline before send
    std::shared_ptr<mindspore::Promise<Response>> promise(new (std::nothrow) mindspore::Promise<Response>());
    // BUS_OOM_EXIT(promise);

    pipeline->push(promise);

    int tempSeq = connectSeq;

    Future<bool> sendResult = HttpClient::GetInstance()->LaunchRequest(request, tempSeq);
    sendResult.OnComplete(
      Defer(GetAID(), &HttpConnectionActor::HandleRequestCompleted, std::placeholders::_1, request));

    return promise->GetFuture();
  }

  void HandleResponse(const Response &response) {
    if (pipeline == nullptr) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
      //                          "Connection has been closed,conSeq=%s", "%d", connectSeq);
      return;
    }

    // process any decoded responses
    bool closeFlag = false;

    if (pipeline->empty()) {
      Disconnect();
      return;
    }

    // cancel responseTimer when response receives
    if (timeOut) {
      TimerTools::Cancel(responseTimer);
    }

    std::shared_ptr<Promise<Response>> promise = pipeline->front();

    promise->SetValue(response);
    pipeline->pop();

    HeaderMap headers = response.headers;
    auto headerIter = headers.find("Connection");
    if ((headerIter == headers.end()) || (headers["Connection"] == "close")) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
      //                          "This is the last response, close the connection, conSeq:%s", "%d", connectSeq);
      closeFlag = true;
      while (!pipeline->empty()) {
        promise = pipeline->front();
        promise->SetFailed(CANNOT_SEND_AFTER_SHUTDOWN);
        pipeline->pop();
      }
    }

    if (closeFlag && pipeline->empty()) {
      Disconnect();
    }

    return;
  }

  Future<bool> Disconnected() { return disconnection.GetFuture(); }

  Future<bool> Disconnect() {
    return Future<bool>(HttpClient::GetInstance()
                          ->Disconnect(connectSeq)
                          .Then(Defer(GetAID(), &HttpConnectionActor::HandleDisconnect, CANNOT_SEND_AFTER_SHUTDOWN)));
  }

  Future<bool> HandleDisconnect(const int errCode) {
    if (pipeline == nullptr) {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
      //                          "Connection has been closed,conSeq=%s", "%d", connectSeq);
      return Future<bool>(true);
    }

    // cancel responseTimer when disconnect receives
    if (timeOut) {
      TimerTools::Cancel(responseTimer);
    }

    // free g_pipeline
    while (!pipeline->empty()) {
      std::shared_ptr<Promise<Response>> promise = pipeline->front();
      promise->SetFailed((errCode == 0) ? CONNECTION_REFUSED : errCode);
      pipeline->pop();
    }
    delete pipeline;
    pipeline = nullptr;

    disconnection.SetValue(true);

    return Future<bool>(true);
  }

  void HandleRequestCompleted(const Future<bool> &ret, const Request &request) {
    // ret should be ok or error
    if (ret.IsError()) {
      // when httpclient returns error, it means the connection has been closed, we only need to clean pipeline
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
      //                          "Request send failed,conSeq=%s", "%d", connectSeq);
      SendResult.SetFailed(CONNECTION_REFUSED);
      HandleDisconnect(CONNECTION_REFUSED);
    } else {
      // launch a timer to check response timeout, call 'HandleRequestTimeOut' when timeout
      if (timeOut) {
        responseTimer = AsyncAfter(request.timeout.IsSome() ? request.timeout.Get() : g_requestTimeout, GetAID(),
                                   &HttpConnectionActor::HandleRequestTimeOut);
      }
    }
    return;
  }

  void HandleRequestTimeOut() {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                        "Launch request timeout,conSeq=%s", "%d", connectSeq);
    HttpClient::GetInstance()
      ->Disconnect(connectSeq)
      .Then(Defer(GetAID(), &HttpConnectionActor::HandleDisconnect, CONNECTION_TIMEOUT));

    return;
  }

 protected:
  void Finalize() override {}

 private:
  int connectSeq;

  Pipeline *pipeline;

  Promise<bool> SendResult;

  Promise<bool> disconnection;

  URL connectUrl;

  bool timeOut;

  Timer responseTimer;
};

// NOTE: A wrapper Class to spawn/terminate 'HttpConnectionActor'
struct HttpConnect::HttpConnection {
  HttpConnection(const int conSeq, const URL &url)
      : conActorId(Spawn(std::make_shared<HttpConnectionActor>(conSeq, url))) {}

  ~HttpConnection() {
    try {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
      //                          "HttpConnect is destroying, aid=%s", "%s", std::string(conActorId).c_str());
      Terminate(conActorId);
    } catch (...) {
    }
  }

  AID conActorId;
};

HttpConnect::HttpConnect(const int conSeq, const URL &url)
    : connection(std::make_shared<HttpConnect::HttpConnection>(conSeq, url)) {}

Future<HttpConnect> HttpConnect::ConnectEstablishedCallback(const int &conSeq, const URL &url) {
  if (conSeq >= 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Connect succeed, conSeq=%s",
    //    "%d",
    //                        conSeq);
    return Future<HttpConnect>(HttpConnect(conSeq, url));
  } else {
    int retCode = 0;
    retCode = retCode - conSeq;
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Connect failed, errCode=%d",
    // retCode);
    return Future<HttpConnect>(MindrtStatus(retCode));
  }
}

Future<Response> HttpConnect::ConnectAndLaunchReqCallback(const int &conSeq, const Request &request) {
  if (conSeq >= 0) {
    //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Connect succeed, conSeq=%s",
    //    "%d",
    //                        conSeq);
    HttpConnect connect = HttpConnect(conSeq, request.url);
    Future<Response> response = connect.LaunchRequest(request, true);
    // NOTE : we must maintain a copy of the HttpConnect(which is reference-counted)
    // until the disconnection promise has been set
    connect.Disconnected().OnComplete([connect]() {});
    return response;
  } else {
    int retCode = 0;
    retCode = retCode - conSeq;
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Connect failed, errCode=%d",
    // retCode);
    return Future<Response>(MindrtStatus(retCode));
  }
}

void HttpConnect::ConnectClosedCallback(const int conSeq, const int errCode) {
  std::string actorName = "CONNECT_" + std::to_string(conSeq);
  (void)Async(AID(actorName), &HttpConnectionActor::HandleDisconnect, errCode);
  return;
}

void HttpConnect::ResponseCompletedCallback(const int conSeq, Response *responsePtr) {
  std::string actorName = "CONNECT_" + std::to_string(conSeq);
  Response responseObj = *responsePtr;
  delete responsePtr;
  Async(AID(actorName), &HttpConnectionActor::HandleResponse, responseObj);
  return;
}

Future<bool> HttpConnect::Disconnect() { return Async(connection->conActorId, &HttpConnectionActor::Disconnect); }

Future<bool> HttpConnect::Disconnected() { return Async(connection->conActorId, &HttpConnectionActor::Disconnected); }

Future<Response> HttpConnect::LaunchRequest(const Request &request, const bool &timeOutFlag) {
  return Async(connection->conActorId, &HttpConnectionActor::LaunchRequest, request, timeOutFlag);
}

Future<HttpConnect> Connect(const URL &url) {
  if (url.ip.IsNone() || url.port.IsNone() || url.scheme.IsNone()) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't connect with no ip,port,scheme.");
    return Future<HttpConnect>(MindrtStatus(INVALID_REQUEST));
  }

  if (url.scheme.Get() != HTTPS_SCHEME && url.scheme.Get() != HTTP_SCHEME) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Only support 'http' and 'https'");
    return Future<HttpConnect>(MindrtStatus(INVALID_REQUEST));
  }

#ifndef SSL_ENABLED
  if (url.scheme.Get() == HTTPS_SCHEME) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't connect to url with 'https' while ssl isnot enable.");
    return Future<HttpConnect>(MindrtStatus(INVALID_REQUEST));
  }
#endif

  return Future<HttpConnect>(
    HttpClient::GetInstance()->Connect(url).Then(std::bind(&HttpConnect::ConnectEstablishedCallback, ::_1, url)));
}

Future<Response> LaunchRequest(const Request &request) {
  // check request
  if (!CheckReqUrl(request.url)) {
    return Future<Response>(MindrtStatus(INVALID_REQUEST));
  }

  if (request.keepAlive) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't create keep-alive request normally.");
    return Future<Response>(MindrtStatus(INVALID_REQUEST));
  }

  HeaderMap headerMap = request.headers;
  auto conItem = headerMap.find("Connection");
  if (headerMap.end() != conItem && headerMap["Connection"] != "close") {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Only 'Connection:close' are allowed in headers.");
    return Future<Response>(MindrtStatus(INVALID_REQUEST));
  }

  if (!CheckReqType(request.method)) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Only 'POST GET PUT DELETE' are allowed.");
    return Future<Response>(MindrtStatus(INVALID_REQUEST));
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "Launch request]%s",
  //                      "ip:%s,port:%d,path:%s", request.url.ip.Get().c_str(), request.url.port.Get(),
  //                      request.url.path.c_str());

  return HttpClient::GetInstance()
    ->Connect(request.url)
    .Then(std::bind(&HttpConnect::ConnectAndLaunchReqCallback, ::_1, request));
}

Future<Response> Post(const URL &url, const Option<std::unordered_map<std::string, std::string>> &headers,
                      const Option<std::string> &body, const Option<std::string> &contentType,
                      const Option<uint64_t> &reqTimeout) {
  if (body.IsNone() && contentType.IsSome()) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't create post request with a content-type but no body");
    return Future<Response>(MindrtStatus(INVALID_REQUEST));
  }

  Request request("POST", false, url);

  if (headers.IsSome()) {
    for (const auto &headerItem : headers.Get()) {
      request.headers[headerItem.first] = headerItem.second;
    }
  }

  if (body.IsSome()) {
    request.body = body.Get();
  }

  if (contentType.IsSome()) {
    request.headers["Content-Type"] = contentType.Get();
  }

  if (reqTimeout.IsSome()) {
    request.timeout = Option<uint64_t>(reqTimeout.Get());
  } else {
    request.timeout = Option<uint64_t>(g_requestTimeout);
  }

  return LaunchRequest(request);
}

Future<Response> Get(const URL &url, const Option<std::unordered_map<std::string, std::string>> &headers,
                     const Option<uint64_t> &reqTimeout) {
  Request request("GET", false, url);

  if (headers.IsSome()) {
    for (const auto &headerItem : headers.Get()) {
      request.headers[headerItem.first] = headerItem.second;
    }
  }

  if (reqTimeout.IsSome()) {
    request.timeout = Option<uint64_t>(reqTimeout.Get());
  } else {
    request.timeout = Option<uint64_t>(g_requestTimeout);
  }

  return LaunchRequest(request);
}

bool CheckReqType(const std::string &method) {
  return (method == "POST" || method == "GET" || method == "PUT" || method == "DELETE");
}

bool CheckReqUrl(const URL &url) {
  if (url.scheme.IsNone()) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't create http request with no scheme.");
    return false;
  }

  if (url.scheme.Get() != HTTPS_SCHEME && url.scheme.Get() != HTTP_SCHEME) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Only support 'http' and 'https'");
    return false;
  }

#ifndef SSL_ENABLED
  if (url.scheme.Get() == HTTPS_SCHEME) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't create http request with 'https' while ssl isnot enable.");
    return false;
  }
#endif

  if (url.ip.IsNone()) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't create http request with no ip.");
    return false;
  }

  if (url.port.IsNone()) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                  "Couldn't create http request with no port");
    return false;
  }
  return true;
}

std::string GetHttpError(int32_t httpErrCode) {
  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Http error:%d", httpErrCode);
  if (httpErrCode == 0) {
    return std::string("Unknown error.");
  }

  return os::Strerror(httpErrCode);
}

void SetHttpRequestTimeOut(uint64_t duration) {
  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Http timeout:%" PRIu64, duration);
  g_requestTimeout = duration;
}

}  // namespace http
}  // namespace mindspore

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http actor
 * Author: j00228908
 * Create: 2019-1-2
 */

#include <algorithm>
#include <map>
#include <memory>

#include "actor/actor.h"
#include "async/future.h"
#include "httpd/http.h"
#include "httpd/http_actor.h"
#include "utils/string_utils.h"

using namespace std;

namespace mindspore {
namespace http {

void HttpActor::Done(const std::string &name, const Request &request, HttpMessage *httpMessage) {
  // if user add route for '/', accept all names
  auto iter = httphandles.find("/");
  if (iter != httphandles.end()) {
    Future<Response> response = httphandles[iter->first](request);
    httpMessage->GetResponsePromise()->Associate(response);
    return;
  } else {
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG,
    //                            "Can not find this handle, name:%s", "%s", name.c_str());
    httpMessage->GetResponsePromise()->Associate(Future<Response>(NotFound()));
  }
  return;
}

void HttpActor::AddRoute(const std::string &name, HttpActor::HttpRequestHandler &&handler) {
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Add endpoint, name:%s", "%s",
  //                      name.c_str());
  httphandles[name] = handler;
}

string HttpActor::GetHttpFunctionName(const string &path) {
  string name = path;
  name = "/" + mindspore::strings::Trim(name, mindspore::strings::PREFIX, "/");
  vector<string> tokens = mindspore::strings::Tokenize(name, "/");
  // remove header(actor name) of request.url.path
  if (!tokens.empty()) {
    name = mindspore::strings::Remove(name, "/" + tokens[0], mindspore::strings::PREFIX);
  }

  // set default handle name
  if (name.empty()) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Set default handle name as '/'.");
    name = "/";
  }
  return name;
}

void HttpActor::HandleHttp(std::unique_ptr<MessageBase> message) {
  HttpMessage *httpMessage = nullptr;
  httpMessage = dynamic_cast<HttpMessage *>(message.get());
  if (httpMessage == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Can't transform to HttpMessage.");
    return;
  }
  const Request &request = httpMessage->GetRequest();
  string name = GetHttpFunctionName(request.url.path);
  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG, "handle name]%s",
  //                      "size=%zd,name=%s,urlfrom=%s", name.size(), name.c_str(), request.url.path.c_str());

  // as '////a/b', we will check '/a/b'
  name = "/" + mindspore::strings::Trim(name, mindspore::strings::PREFIX, "/");

  // as '/a/b/////', we will check '/a/b/', if find '/a/b', returns failed
  if (name.back() == '/') {
    name = mindspore::strings::Trim(name, mindspore::strings::SUFFIX, "/");
    auto iter = httphandles.find(name);
    if (iter != httphandles.end()) {
      Done(name, request, httpMessage);
      return;
    }
  }

  // as '/a/b/c', if we want '/a/b', do as belows to meet the best match
  while (name != "/" && !name.empty()) {
    if (name.back() == '/') {
      name = mindspore::strings::Trim(name, mindspore::strings::SUFFIX, "/");
    }

    auto iter = httphandles.find(name);
    if (iter != httphandles.end()) {
      Future<Response> response = httphandles[iter->first](request);
      httpMessage->GetResponsePromise()->Associate(response);
      return;
    }

    vector<string> tokens = mindspore::strings::Tokenize(name, "/");
    if (tokens.empty()) {
      // name is '/'
      break;
    } else {
      name = mindspore::strings::Remove(name, "/" + tokens[tokens.size() - 1], mindspore::strings::SUFFIX);
    }
  }
  Done(name, request, httpMessage);
  return;
}

}  // namespace http
}  // namespace mindspore

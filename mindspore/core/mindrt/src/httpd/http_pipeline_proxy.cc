/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http pipeline proxy
 * Author: j00228908
 * Create: 2019-1-2
 */

#include "httpd/http_pipeline_proxy.h"
#include <deque>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "httpd/http_iomgr.h"
#include "httpd/http.h"
#include "actor/actormgr.h"
#include "async/defer.h"
#include "async/future.h"
#include "evloop/evloop.h"
#include "iomgr/linkmgr.h"
#include "utils/os_utils.h"

using namespace std;
using std::placeholders::_1;

using namespace mindspore;
using namespace http;

namespace mindspore {
namespace http {

void HttpPipelineProxy::Process(const Request &request, const Future<Response> &responseFuture) {
  DataItem *item = new (std::nothrow) DataItem(request, responseFuture);
  // BUS_OOM_EXIT(item);
  dataItem.push_back(item);
  if (dataItem.size() == 1) {
    HandleNextCallback();
  }
}

void HttpPipelineProxy::HandleNextCallback() {
  if (dataItem.size() > 0) {
    (void)dataItem.front()->responseFuture.OnComplete(
      Defer(GetAID(), &HttpPipelineProxy::ReceiveHttpResponseCallback, ::_1, dataItem.front()->request));
  }
}

void HttpPipelineProxy::ReceiveHttpResponseCallback(const Future<Response> &future, const Request &request) {
  //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
  //                  "Handle response from application layer.");

  if (dataItem.empty()) {
    //  BUS_EXIT("Pipeline is empty.");
  }

  DataItem *item = dataItem.front();

  if (future == item->responseFuture) {
    bool result = HandleResponse(future, request);
    dataItem.pop_front();
    delete item;
    item = nullptr;

    if (result) {
      HandleNextCallback();
    }
  } else {
    // BUS_EXIT("Pipeline is error.");
  }
}

bool HttpPipelineProxy::HandleResponse(const Future<Response> &responseFuture, const Request &request) {
  Response response = responseFuture.Get();
  // encode response
  ostringstream output;
  output << "HTTP/1.1 " << static_cast<int>(response.retCode) << "\r\n";

  auto iter = response.headers.begin();
  while (iter != response.headers.end()) {
    output << iter->first << ": " << iter->second << "\r\n";
    ++iter;
  }

  if (request.keepAlive) {
    if (response.headers.find("Connection") != response.headers.end()) {
      if (response.headers["Connection"] == "close") {
        output << "Connection: close\r\n";
      }
    } else {
      output << "Connection: Keep-Alive\r\n";
    }
  } else {
    output << "Connection: close\r\n";
  }

  // NOTE: Now we only send fixed-length message. Chunked message is not
  // supported.
  string body = response.body;
  if (body.size() > 0) {
    output << "Content-Length: " << body.size() << "\r\n";
    output << "\r\n";
    output.write(body.data(), body.size());
  } else {
    output << "Content-Length: 0\r\n";
    output << "\r\n";
  }

  shared_ptr<TCPMgr> tcpmgr = dynamic_pointer_cast<TCPMgr>(ActorMgr::GetIOMgrRef(string("tcp")));

  if (tcpmgr != nullptr) {
    MessageBase *msg = new (std::nothrow) MessageBase(MessageBase::Type::KHTTP);
    // BUS_OOM_EXIT(msg);
    msg->body = output.str();
    //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_DEBUG, PID_LITEBUS_LOG,
    //                            "Encode msg]request url,response code, body size: %s", "url:%s,code:%d,size:%zd",
    //                            request.url.path.c_str(), response.retCode, body.size());
    tcpmgr->Send(msg, connection, conSeq);
  } else {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "tcp protocol is not exist.");
  }
  return true;
}

}  // namespace http
}  // namespace mindspore

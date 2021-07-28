/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http pipeline proxy
 * Author: j00228908
 * Create: 2019-1-2
 */

#ifndef HTTP_PIPELINE_PROXY_H
#define HTTP_PIPELINE_PROXY_H

#include <deque>
#include <string>
#include "async/future.h"
#include "httpd/http.h"
#include "actor/actor.h"

namespace mindspore {
class EvLoop;
class Connection;
namespace http {

class HttpPipelineProxy : public ActorBase {
 public:
  explicit HttpPipelineProxy(const std::string &name, Connection *tempConnection, int tempConSeq)
      : ActorBase(name), connection(tempConnection), conSeq(tempConSeq) {}

  ~HttpPipelineProxy() override {}

  void Process(const Request &request, const Future<Response> &future);

  void ReceiveHttpResponseCallback(const Future<Response> &future, const Request &request);

 protected:
  void Finalize() override {
    while (!dataItem.empty()) {
      DataItem *item = dataItem.front();
      dataItem.pop_front();
      delete item;
      item = nullptr;
    }
  }

 private:
  void HandleNextCallback();

  bool HandleResponse(const Future<Response> &responseFuture, const Request &request);

  Connection *connection = nullptr;

  int conSeq;

  struct DataItem {
    DataItem(const Request &req, const Future<Response> &future) : request(req), responseFuture(future) {}
    const Request request;
    Future<Response> responseFuture;
  };

  std::deque<DataItem *> dataItem;

  HttpPipelineProxy(const HttpPipelineProxy &);
  HttpPipelineProxy &operator=(const HttpPipelineProxy &);
};
}  // namespace http
}  // namespace mindspore
#endif

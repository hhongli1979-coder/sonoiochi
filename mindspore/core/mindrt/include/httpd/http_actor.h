/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http actor
 * Author: j00228908
 * Create: 2019-1-2
 */

#ifndef __HTTP_ACTOR_HPP__
#define __HTTP_ACTOR_HPP__

#include <algorithm>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <vector>
#include "actor/actor.h"
#include "httpd/http.h"

namespace mindspore {
namespace http {

class HttpActor : public mindspore::ActorBase {
 public:
  typedef std::function<mindspore::Future<http::Response>(const http::Request &)> HttpRequestHandler;

  explicit HttpActor(const std::string &name) : mindspore::ActorBase(name) {}

  ~HttpActor() override {}

  void AddRoute(const std::string &name, HttpRequestHandler &&handler);

  template <typename T>
  void AddRoute(const std::string &name, Future<Response> (T::*method)(const Request &)) {
    HttpRequestHandler handler = std::bind(method, dynamic_cast<T *>(this), std::placeholders::_1);

    AddRoute(name, std::move(handler));
  }

 protected:
  virtual void HandleHttp(std::unique_ptr<MessageBase> msg) override;

 private:
  void Done(const std::string &name, const Request &request, HttpMessage *httpMessage);
  std::string GetHttpFunctionName(const std::string &path);
  std::map<std::string, HttpRequestHandler> httphandles;
};

}  // namespace http
}  // namespace mindspore
#endif

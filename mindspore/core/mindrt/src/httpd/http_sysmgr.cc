/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http sysmgr
 * Author: l00353849
 * Create: 2019-1-2
 */

#include "httpd/http_sysmgr.h"
#include "async/asyncafter.h"
#include "async/future.h"
#include "httpd/http_actor.h"
using namespace std;
namespace mindspore {
namespace http {

const int DURATION_MAX = 24 * 3600 * 1000;

Future<Response> HttpSysMgr::VlogToggle(const http::Request &request) {
  //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "url,method,client,body size:
  //    %s",
  //                        "u:%s,m:%s,c:%s,s:%zd", request.url.path.c_str(), request.method.c_str(),
  //                        request.client.Get().c_str(), request.body.size());
  if (request.method != "POST") {
    return Future<Response>(BadRequest("Invalid method '" + request.method + "'.\n"));
  }
  auto iterLevel = request.url.query.find("level");
  auto iterDuration = request.url.query.find("duration");
  if ((iterLevel == request.url.query.end()) || (iterDuration == request.url.query.end())) {
    return Future<Response>(Ok("level or duration is null. orgLevel=" + std::to_string(0) + "\n"));
  }
  std::string level = iterLevel->second;
  std::string duration = iterDuration->second;

  Try<int> v = Try<int>(atoi(level.c_str()));

  if (v.IsError()) {
    return Future<Response>(BadRequest(v.GetErrorCode() + ".\n"));
  }

  // if level is not '0' but convert to 0, also consider as fail
  bool invalidLevelStr = (level != "0" && v.Get() == 0);
  if (v.Get() < 0 || invalidLevelStr) {
    return Future<Response>(BadRequest("Invalid level '" + level + "'.\n"));
  } else if (v.Get() < orgLevel) {
    return Future<Response>(BadRequest("'" + level + "' < orgLevel level.\n"));
  }

  Try<int> d = Try<int>(atoi(duration.c_str()));

  if (d.IsError()) {
    return Future<Response>(BadRequest(d.GetErrorCode() + ".\n"));
  }

  // duration should between 0 and max duration
  if (d.Get() <= 0 || d.Get() > DURATION_MAX) {
    return Future<Response>(BadRequest("Invalid duration '" + duration + "'.\n"));
  }

  //  ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Set vlog level: %s",
  //                      "level:%d,duration:%d", v.Get(), d.Get());

  //  return SetVlog(v.Get(), d.Get()).Then([&]() -> Response {
  //    return Ok("vlog set success!v=" + level + ", d=" + duration);
  //  });
  return Future<Response>(Ok("vlog set success!v=" + level + ", d=" + duration));
}

Future<bool> HttpSysMgr::SetVlog(int level, const Duration &duration) {
  // vlog level to output
  Set(level);
  if (level != orgLevel) {
    timeWatch = duration;
    AsyncAfter(timeWatch.Remaining(), GetAID(), &HttpSysMgr::VlogReset);
  }
  return Future<bool>(true);
}

}  // namespace http
}  // namespace mindspore

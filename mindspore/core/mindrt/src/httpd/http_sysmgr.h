/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: http sysmgr
 * Author: l00353849
 * Create: 2019-1-2
 */

#ifndef __HTTP_VLOGMGR_HPP__
#define __HTTP_VLOGMGR_HPP__

#include "async/common.h"
#include "httpd/http_actor.h"
#include "timer/duration.h"
#include "timer/timewatch.h"

namespace mindspore {
namespace http {
class HttpSysMgr : public HttpActor {
 public:
  HttpSysMgr(const std::string &name) : HttpActor(name), orgLevel(0) {}

  ~HttpSysMgr() override {}

  Future<bool> SetVlog(int level, const mindspore::Duration &duration);

 protected:
  virtual void Init() override {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Initialize Vlog Manager");
    AddRoute("/toggle", &HttpSysMgr::VlogToggle);
  }

 private:
  Future<http::Response> VlogToggle(const http::Request &request);

  void Set(int v) const {
    //    if (FLAGS_v != v) {
    //      const std::string str = "set v log level:";
    //      VLOG(FLAGS_v) << str << v;
    //      FLAGS_v = v;
    __sync_synchronize();
  }

  void VlogReset() {
    if (timeWatch.Expired()) {
      Set(orgLevel);
    }
  }
  TimeWatch timeWatch;
  const int32_t orgLevel;
};

}  // namespace http
}  // namespace mindspore
#endif

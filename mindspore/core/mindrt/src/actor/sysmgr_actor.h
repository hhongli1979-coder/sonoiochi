/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: sysmgr actor
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef __SYSMGR_ACTOR_HPP__
#define __SYSMGR_ACTOR_HPP__
#ifdef USE_FUSE_CAL
#include <queue>
#include <string>
#include <memory>
#include "async/async.h"
#include "async/asyncafter.h"
#include "actor/actorapp.h"

namespace mindspore {
const char SYSMGR_ACTOR_NAME[] = "SysMgrActor";
const char METRICS_SEND_MSGNAME[] = "SendMetrics";
const int LINK_RECYCLE_PERIOD_MIN = 20;
const int LINK_RECYCLE_PERIOD_MAX = 360;
const int SYSMGR_TIMER_DURATION = 6000000;
const int SYSMGR_DEFAULT_THREAD_NUM = 20;

using IntTypeMetrics = std::queue<int>;
using StringTypeMetrics = std::queue<std::string>;

class MetricsMessage : public MessageBase {
 public:
  explicit MetricsMessage(const std::string &tfrom, const std::string &tTo, const std::string &tName,
                          const IntTypeMetrics &tInts = IntTypeMetrics(),
                          const StringTypeMetrics &tStrings = StringTypeMetrics())
      : MessageBase(AID(tfrom), AID(tTo), tName), intTypeMetrics(tInts), stringTypeMetrics(tStrings) {}

  ~MetricsMessage() override = default;

  void PrintMetrics();

 private:
  IntTypeMetrics intTypeMetrics;
  StringTypeMetrics stringTypeMetrics;
};

class SysMgrActor : public mindspore::AppActor {
 public:
  explicit SysMgrActor(const std::string &name, const Duration &duration)
      : mindspore::AppActor(name), printSendMetricsDuration(duration) {
    linkRecyclePeriod = 0;
  }

  ~SysMgrActor() override = default;

  ActorThreadPool *get_thread_pool() { return this->pool_; }

 protected:
  void Init() override {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "Initiaize SysMgrActor");

    // register receive handle
    Receive("SendMetrics", &SysMgrActor::HandleSendMetricsCallback);

    // start sys manager timers
    (void)AsyncAfter(printSendMetricsDuration, GetAID(), &SysMgrActor::SendMetricsDurationCallback);

    char *linkRecycleEnv = getenv("LITEBUS_LINK_RECYCLE_PERIOD");
    if (linkRecycleEnv != nullptr) {
      int period = 0;
      // try {
      period = std::stoi(linkRecycleEnv);
      // } catch (...) {
      //        ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "stoi fail:%s", "%s",
      //                            linkRecycleEnv);
      // period = 0;
      //}
      if (period >= LINK_RECYCLE_PERIOD_MIN && period <= LINK_RECYCLE_PERIOD_MAX) {
        // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "link recycle set:%d", period);
        linkRecyclePeriod = period;
        (void)AsyncAfter(linkRecycleDuration, GetAID(), &SysMgrActor::LinkRecycleDurationCallback);
      }
    }
  }

 private:
  void SendMetricsDurationCallback();
  void HandleSendMetricsCallback(const AID &from, std::unique_ptr<MetricsMessage> message);
  void LinkRecycleDurationCallback();
  Duration printSendMetricsDuration;
  static Duration linkRecycleDuration;
  int linkRecyclePeriod;
};

}  // namespace mindspore
#endif
#endif

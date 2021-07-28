/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: sysmgr actor
 * Author: z00356612
 * Create: 2019-1-2
 */

#include "actor/sysmgr_actor.h"
#include "actor/actormgr.h"
#include "actor/iomgr.h"

namespace mindspore {

Duration SysMgrActor::linkRecycleDuration = 10000;

void MetricsMessage::PrintMetrics() {
  // print sendMetrics by default, in the future we can add more metrics format
  std::ostringstream out;

  while (!intTypeMetrics.empty()) {
    out << intTypeMetrics.front() << "-";
    intTypeMetrics.pop();
  }

  out << "|";

  while (!stringTypeMetrics.empty()) {
    std::string stringMetric = stringTypeMetrics.front();
    if (stringMetric.empty()) {
      out << "null"
          << "-";
    } else {
      out << stringMetric << "-";
    }

    stringTypeMetrics.pop();
  }

  //    ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG,
  //                        "[format:fd-err-sum-size|to-okmsg-failmsg]%s", "[value:%s]", out.str().c_str());
}

void SysMgrActor::SendMetricsDurationCallback() {
  std::string protocol = "tcp";
  std::shared_ptr<IOMgr> ioMgrRef = ActorMgr::GetIOMgrRef(protocol);
  if (ioMgrRef == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "tcp protocol is not exist.");
  } else {
    ioMgrRef->CollectMetrics();
  }

  (void)AsyncAfter(printSendMetricsDuration, GetAID(), &SysMgrActor::SendMetricsDurationCallback);
}

void SysMgrActor::HandleSendMetricsCallback(const AID &from, std::unique_ptr<MetricsMessage> message) {
  if (message == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "Can't transform to
    // MetricsMessage.");
    return;
  }
  message->PrintMetrics();
  return;
}

void SysMgrActor::LinkRecycleDurationCallback() {
  std::string protocol = "tcp";
  std::shared_ptr<IOMgr> ioMgrRef = ActorMgr::GetIOMgrRef(protocol);
  if (ioMgrRef == nullptr) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "tcp protocol is not exist.");
  } else {
    ioMgrRef->LinkRecycleCheck(linkRecyclePeriod);
  }

  (void)AsyncAfter(linkRecycleDuration, GetAID(), &SysMgrActor::LinkRecycleDurationCallback);
}

}  // namespace mindspore

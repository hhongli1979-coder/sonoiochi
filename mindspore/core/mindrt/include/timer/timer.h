/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: timer instance
 * Author: l00353849
 * Create: 2019-2-25
 */

#ifndef __LITEBUS_TIMER_HPP__
#define __LITEBUS_TIMER_HPP__
#ifdef USE_FUSE_CAL
#include "actor/aid.h"
#include "timer/timewatch.h"
namespace mindspore {
class Timer {
 public:
  Timer();
  ~Timer();
  bool operator==(const Timer &that) const;
  // run this timer's thunk.
  void operator()() const;
  TimeWatch GetTimeWatch() const;
  AID GetTimerAID() const;
  uint64_t GetTimerID() const;

 private:
  friend class TimerTools;

  Timer(uint64_t timerId, const TimeWatch &timeWatch, const AID &timeAid, const std::function<void()> &handler);

  uint64_t id;
  TimeWatch t;
  AID aid;
  std::function<void()> thunk;
};

}  // namespace mindspore
#endif
#endif

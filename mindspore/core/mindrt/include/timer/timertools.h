/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: timer function
 * Author: l00353849
 * Create: 2019-2-25
 */

#ifndef __LITEBUS_TIMETOOLS_HPP__
#define __LITEBUS_TIMETOOLS_HPP__
#ifdef USE_FUSE_CAL
#include <atomic>
#include <list>
#include <map>
#include <set>
#include "timer/duration.h"
#include "timer/timer.h"
namespace mindspore {
class TimerTools {
 public:
  static bool Initialize();
  static void Finalize();
  static Timer AddTimer(const Duration &duration, const AID &aid, const std::function<void()> &thunk);
  static bool Cancel(const Timer &timer);
  static std::atomic_bool g_initStatus;
};
}  // namespace mindspore
#endif
#endif

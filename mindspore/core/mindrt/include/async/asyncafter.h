/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: async with time
 * Author: H00227211
 * Create: 2019-2-28
 */

#ifndef __LITEBUS_ASYNCAFTER_HPP__
#define __LITEBUS_ASYNCAFTER_HPP__
#ifdef USE_FUSE_CAL
#include <utility>
#include "async/async.h"
#include "timer/timertools.h"
constexpr mindspore::Duration MILLISECONDS = 1;
constexpr mindspore::Duration SECONDS = 1000;

namespace mindspore {
template <typename T>
Timer AsyncAfter(const Duration &duration, const AID &aid, void (T::*method)()) {
  return TimerTools::AddTimer(duration, aid, [=]() { Async(aid, method); });
}

template <typename T, typename Arg0, typename Arg1>
Timer AsyncAfter(const Duration &duration, const AID &aid, void (T::*method)(Arg0), Arg1 &&arg) {
  return TimerTools::AddTimer(duration, aid, [=]() { Async(aid, method, arg); });
}

template <typename T, typename... Args0, typename... Args1>
Timer AsyncAfter(const Duration &duration, const AID &aid, void (T::*method)(Args0...), Args1 &&... args) {
  std::function<void(Args0...)> f([=](Args0... args0) { Async(aid, method, args0...); });

  auto handler = std::bind(f, args...);

  return TimerTools::AddTimer(duration, aid, [=]() { Async(aid, std::move(handler)); });
}

};  // namespace mindspore
#endif
#endif

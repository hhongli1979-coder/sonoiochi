/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: time info of timer
 * Author: l00353849
 * Create: 2019-2-25
 */

#ifndef __LITEBUS_TIMEWATCH_HPP__
#define __LITEBUS_TIMEWATCH_HPP__
#ifdef USE_FUSE_CAL
#include "timer/duration.h"
namespace mindspore {
constexpr Duration MICRTONANO = 1000;
constexpr Duration MILLITOMICR = 1000;
constexpr Duration SECTOMILLI = 1000;
class TimeWatch {
 public:
  TimeWatch();

  explicit TimeWatch(const Duration &duration);

  TimeWatch(const TimeWatch &that);
  ~TimeWatch();

  // Constructs a Time instance that is the 'duration' from now.
  static TimeWatch In(const Duration &duration);

  static Duration Now();

  TimeWatch &operator=(const TimeWatch &that);

  TimeWatch &operator=(const Duration &duration);

  bool operator==(const TimeWatch &that) const;

  bool operator<(const TimeWatch &that) const;

  bool operator<=(const TimeWatch &that) const;

  // Returns the value of the timewatch as a Duration object.
  Duration Time() const;

  // Returns the amount of time remaining.
  Duration Remaining() const;

  // return true if the time expired.
  bool Expired() const;

 private:
  Duration duration;
};

}  // namespace mindspore
#endif
#endif

/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_CORE_UTILS_TIMING_H_
#define MINDSPORE_CORE_UTILS_TIMING_H_

#include <chrono>
#include <map>
#include <vector>
#include <mutex>
#include <thread>

#include "mindapi/base/macros.h"

#define CLOCK_TYPE system_clock

#define NOW() CTiming::GetInstance().Now()
#define RECORD(type_name, item_name, tp1, tp2, level) CTiming::GetInstance().Record(type_name, item_name, tp1, tp2, level)

using namespace std::chrono;
typedef std::chrono::CLOCK_TYPE::time_point TimePoint;

namespace mindspore {
struct TimeInfo {
  int64_t start;
  int64_t duration;
  std::thread::id t_id;
};
class MS_CORE_API CTiming {
 public:
  CTiming();
  ~CTiming();

  static CTiming& GetInstance();

  TimePoint Now();

  void Record(const std::string &type_name, const std::string &item_name, const TimePoint &tp1, const TimePoint &tp2, int level = 0);

  void Stats(int level);

  void IncRound();

 private:
  std::map<std::string /*type name*/, std::map<std::string /*item name*/, std::vector<struct TimeInfo>>> time_database_;
  int skip_round_ {0};
  int curr_round_ {0};
  bool skip_record_ {false};
  int level_ {0};
  void Print(const std::string &str);
  void ToFile(const std::string &name, const std::string &msg);
  void ToTracing();
  std::mutex mutex_;
  std::mutex ts_mutex_;
};

MS_CORE_API std::string ClipScope(const std::string &full_name);
}

#endif  // MINDSPORE_CORE_UTILS_TIMING_H_

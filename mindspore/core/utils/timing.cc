/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "utils/timing.h"

#include <iostream>
#include <fstream>
#include "mindapi/base/logging.h"

namespace mindspore {
CTiming::CTiming() {
  auto skip_round = getenv("MS_DEV_CTIMING_SKIP_ROUND");
  if (skip_round != nullptr) {
    skip_round_ = atoi(skip_round);
  }

  auto skip_record = getenv("MS_DEV_CTIMING_SKIP_RECORD");
  if (skip_record != nullptr) {
    skip_record_ = true;
  }

  auto time_level = getenv("MS_DEV_CTIMING_LEVEL");
  if (time_level != nullptr) {
    level_ = atoi(time_level);
  }
}

CTiming::~CTiming() {
  Stats(level_);  
}

CTiming &CTiming::GetInstance() {
  static CTiming timing;
  return timing;
}

TimePoint CTiming::Now() {
  if (skip_record_) {
    return TimePoint();
  }

  std::lock_guard<std::mutex> lock(ts_mutex_);
  return CLOCK_TYPE::now();
}

void CTiming::IncRound() {
  curr_round_++;
}

void CTiming::Record(const std::string &type_name, const std::string &item_name, const TimePoint &tp1, const TimePoint &tp2, int level) {
  if (skip_record_) {
    return;
  }

  if (level > level_) {
    return;
  }

  if (skip_round_ > 0 && (curr_round_ - 1) <= skip_round_) {
    return;
  }

  auto short_name = ClipScope(item_name);
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = time_database_.find(type_name);
  auto start = duration_cast<microseconds>(tp1.time_since_epoch()).count();
  auto duration_us = duration_cast<duration<int64_t, std::ratio<1, 1000000>>>(tp2 - tp1).count();
  auto t_id = std::this_thread::get_id();
  struct TimeInfo info = {start, duration_us, t_id};
  if (it == time_database_.end()) {
    std::map<std::string /*item name*/, std::vector<struct TimeInfo>> durations;
    durations[short_name] = {info};
    time_database_[type_name] = durations;
  } else {
    auto it_item = time_database_[type_name].find(short_name);
    if (it_item != time_database_[type_name].end()) {
      (void)it_item->second.emplace_back(info);
    } else {
      time_database_[type_name][short_name] = {info};
    }
  }
}

void CTiming::Stats(int level) {
  if (skip_record_) {
    return;
  }

  if (time_database_.empty()) {
    Print("============================Nothing to stats in CTming.===============================");
    return;
  }

  Print("==============================Begin stats CTming========================================");
  Print("==================================Base Info============================================");
  for (auto &type_it : time_database_) {
    auto item_num = type_it.second.size();
    int64_t total_duration = 0;
    auto repeat_times = type_it.second.begin()->second.size();
    for (auto &item_it : type_it.second) {
      for (auto dura : item_it.second) {
        total_duration += dura.duration;
      }
    }
    Print("**************************");
    Print("Type: " + type_it.first);
    
    std::stringstream ss;
    ss << "Item num: " << item_num;
    Print(ss.str());
    std::stringstream ss_repeat;
    ss_repeat << "Repeat Times: " << repeat_times;
    Print(ss_repeat.str());
    std::stringstream ss1;
    ss1 << "Total duration: " << total_duration;
    Print(ss1.str());
    std::stringstream ss2;
    ss2 << "Avg duration: "  << total_duration / (int64_t)(item_num * repeat_times);
    Print(ss2.str());
    Print("**************************");
  }

  if (level > 0) {
    Print("==================================Details============================================");
    for (auto &type_it : time_database_) {
      
      std::stringstream ss;
      for (auto &item_it : type_it.second) {
        for (size_t i = 0; i < item_it.second.size(); i++) {
          ss << item_it.first << " , " << i << ", " << item_it.second[i].duration << std::endl;
        }
      }
      auto file_name = type_it.first + ".csv";
      Print("Export details of " + type_it.first + " to " + file_name);
      ToFile(file_name, ss.str());
    }
  }

  ToTracing();
}

void CTiming::ToTracing() {
  std::stringstream ss;
  static std::vector<std::string> color_scheme = {
    "good",
    "yellow",
    "cq_build_attempt_passed",
    "cq_build_attempt_failed",
    "vsync_highlight_color",
    "thread_state_iowait",
    "thread_state_running",
    "terrible",
    "older_used_memory_column"};
  ss << "[" << std::endl;
  size_t idx = 0;
  for (auto &type_it : time_database_) {
    for (auto &item_it : type_it.second) {
      for (auto &info : item_it.second) {
        ss << "{\"name\": \"" << item_it.first << "\", \"cat\": \"" << type_it.first << "\", ";
        ss << "\"ph\": \"X\", \"ts\": " << info.start << ", \"dur\": " << info.duration << ", ";
        ss << "\"pid\": 0, \"tid\": " << info.t_id << ",";
        ss << "\"cname\": \"" << color_scheme[idx % color_scheme.size()] << "\"";
        ss << "}," << std::endl;  
      }
    }
    idx++;
  }

  ss << "]";
  auto str = ss.str();
  str.replace(str.rfind(","), 1, "");
  ToFile("ctiming_timeline.json", str);
}

void CTiming::Print(const std::string &str) {
  std::cout << str << std::endl;
}

void CTiming::ToFile(const std::string &name, const std::string &msg) {
  std::ofstream outfile;
  outfile.open(name);
  outfile << msg;
  outfile.close();
}

std::string ClipScope(const std::string &full_name) {
  auto pos = full_name.rfind("/");
  if (pos == std::string::npos) {
    return full_name;
  }
  return full_name.substr(pos + 1);
}
}  // namespace mindspore

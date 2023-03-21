//
// Created by jojo on 2023/3/21.
//

#include "thread_timeline.h"

#include "nlohmann/json.hpp"
#include "include/common/debug/common.h"

namespace mindspore {
namespace pynative {
namespace {
constexpr auto kStrName = "name";
constexpr auto kStrPh = "ph";
constexpr auto kStrPid = "pid";
constexpr auto kStrTid = "tid";
constexpr auto kStrTs = "ts";
std::string GetPhString(kTimelinePh ph) {
  static const std::map<kTimelinePh, std::string> kPhMap = {{kTimelinePh::kTimelineBegin, "B"},
                                                            {kTimelinePh::kTimelineEnd, "E"}};
  return kPhMap.find(ph)->second;
}

std::string GetTidString(kTimelineTid tid) {
  static const std::map<kTimelineTid, std::string> kTidMap = {{kTimelineTid::kPyTask, "1py_task"},
                                                              {kTimelineTid::kFpTask, "2fp_task"},
                                                              {kTimelineTid::kBpTask, "4bp_task"},
                                                              {kTimelineTid::kBackendTask, "3backend_task"}};
  return kTidMap.find(tid)->second;
}

static uint64_t MakeId() {
  // Use atomic to make id generator thread safe.
  static std::atomic<uint64_t> last_id{1};
  return last_id.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

uint64_t ThreadTimeline::GetTime() {
  auto now = std::chrono::steady_clock::now();
  int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
  return static_cast<uint64_t>(us);
}

TimelineObj::TimelineObj(kTimelineTid tid, uint64_t ts_start, uint64_t ts_end)
    : id_(MakeId()), tid_(tid), ts_start_(ts_start), ts_end_(ts_end) {}

ThreadTimeline &ThreadTimeline::GetInstance() {
  static ThreadTimeline instance;
  return instance;
}

void ThreadTimeline::Init() {
  start_ = ThreadTimeline::GetTime();
  if (timeline_data_map_.empty()) {
    timeline_data_map_ = {{kTimelineTid::kPyTask, std::vector<TimelineObj>()},
                          {kTimelineTid::kFpTask, std::vector<TimelineObj>()},
                          {kTimelineTid::kBpTask, std::vector<TimelineObj>()},
                          {kTimelineTid::kBackendTask, std::vector<TimelineObj>()}};
  }
}

void ThreadTimeline::Record(const TimelineObj &obj) { timeline_data_map_[obj.tid_].emplace_back(obj); }

void ThreadTimeline::Parse() {
  if (timeline_data_map_.empty()) {
    return;
  }
  nlohmann::json out;
  for (auto &timeline_data : timeline_data_map_) {
    for (auto &item : timeline_data.second) {
      nlohmann::json record_start;
      // TODO(caifubi): add op name.
      record_start[kStrName] = "task" + std::to_string(item.id_);
      record_start[kStrPh] = GetPhString(kTimelinePh::kTimelineBegin);
      record_start[kStrPid] = std::to_string(getpid());
      record_start[kStrTid] = GetTidString(item.tid_);
      record_start[kStrTs] = item.ts_start_ - start_;

      nlohmann::json record_end;
      record_end[kStrName] = "task" + std::to_string(item.id_);
      record_end[kStrPh] = GetPhString(kTimelinePh::kTimelineEnd);
      record_end[kStrPid] = std::to_string(getpid());
      record_end[kStrTid] = GetTidString(item.tid_);
      record_end[kStrTs] = item.ts_end_ - start_;

      out.emplace_back(record_start);
      out.emplace_back(record_end);
    }
  }
  DumpJson(out.dump());
  timeline_data_map_.clear();
}

void ThreadTimeline::DumpJson(const std::string &json) const {
  std::string filename = "async_timeline.json";
  (void)Common::SaveStringToFile(filename, json);
}
}  // namespace pynative
}  // namespace mindspore

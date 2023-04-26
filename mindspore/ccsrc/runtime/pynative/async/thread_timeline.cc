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

std::string GetTypeString(kTimelineType type) {
  static const std::map<kTimelineType, std::string> kTidMap = {{kTimelineType::kTypePyTask, "py_"},
                                                              {kTimelineType::kTypeFpTask, "fp_"},
                                                               {kTimelineType::kTypeFpTask2, "fp2_"},
                                                              {kTimelineType::kTypeBpTask, "bp_"},
                                                              {kTimelineType::kTypeBackendTask, "backend_"},
                                                              {kTimelineType::kTypeWaitValueTask, "WaitValue"},
                                                              {kTimelineType::kTypeWaitAbsTask, "WaitAbs"},
                                                               {kTimelineType::kTypeGraphTask, "Graph_"},
                                                               {kTimelineType::kTypeDoCastTask, "DoCast_"},
                                                               {kTimelineType::kTypeInferTask, "Infer_"},
                                                               {kTimelineType::kTypeGetOutputTask, "GetOut_"},
                                                               {kTimelineType::kTypeOpGradTask, "OpGrad_"}
  };
  return kTidMap.find(type)->second;
}
}  // namespace

uint64_t ThreadTimeline::GetTime() {
  auto now = std::chrono::steady_clock::now();
  int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
  return static_cast<uint64_t>(us);
}

TimelineObj::TimelineObj(std::string name,
                         std::thread::id tid,
                         kTimelineType type,
                         uint64_t ts_start,
                         uint64_t ts_end)
  : name_(std::move(name)), tid_(tid), type_(type), ts_start_(ts_start), ts_end_(ts_end) {}

ThreadTimeline &ThreadTimeline::GetInstance() {
  static ThreadTimeline instance;
  return instance;
}

void ThreadTimeline::Init() {
  start_ = ThreadTimeline::GetTime();
}

void ThreadTimeline::Record(const TimelineObj &obj) { t_timeline_data_.emplace_back(obj); }

void ThreadTimeline::Combine() {
  if (combined_) {
    return;
  }
  std::unique_lock<std::mutex> lock(m_);
  for (auto &item : t_timeline_data_) {
    timeline_data_map_[item.tid_].emplace_back(item);
  }
  combined_ = true;
}

std::string TidToString(const std::thread::id &tid) {
  std::stringstream ss;
  ss << tid;
  return ss.str();
}

void ThreadTimeline::Parse() {
  if (timeline_data_map_.empty()) {
    return;
  }
  nlohmann::json out;
  for (auto &timeline_data: timeline_data_map_) {
    for (auto &item: timeline_data.second) {
      nlohmann::json record_start;
      // TODO(caifubi): add op name.
      record_start[kStrName] = GetTypeString(item.type_) + item.name_;
      record_start[kStrPh] = GetPhString(kTimelinePh::kTimelineBegin);
      record_start[kStrPid] = std::to_string(getpid());
      record_start[kStrTid] = TidToString(item.tid_);
      record_start[kStrTs] = item.ts_start_ - start_;

      nlohmann::json record_end;
      record_end[kStrName] = GetTypeString(item.type_) + item.name_;
      record_end[kStrPh] = GetPhString(kTimelinePh::kTimelineEnd);
      record_end[kStrPid] = std::to_string(getpid());
      record_end[kStrTid] = TidToString(item.tid_);
      record_end[kStrTs] = item.ts_end_ - start_;

      out.emplace_back(record_start);
      out.emplace_back(record_end);
    }
  }
  DumpJson(out.dump());
  timeline_data_map_.clear();
}

void ThreadTimeline::DumpJson(const std::string &json) const {
  auto ts = ThreadTimeline::GetTime();
  std::string filename = "async_timeline_" + std::to_string(ts) + ".json";
  (void) Common::SaveStringToFile(filename, json);
}
}  // namespace pynative
}  // namespace mindspore

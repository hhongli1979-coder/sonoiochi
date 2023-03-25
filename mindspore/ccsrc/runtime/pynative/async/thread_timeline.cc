//
// Created by jojo on 2023/3/21.
//

#include "runtime/pynative/async/thread_timeline.h"

#include <utility>

#include "nlohmann/json.hpp"
#include "include/common/debug/common.h"
#include "runtime/pynative/async/task.h"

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

std::string GetTaskType(TaskType type) {
  static const std::map<TaskType, std::string> kTaskTypeMap = {{TaskType::kPyTask, "python_task"},
                                                              {TaskType::kForwardTask, "forward_task"},
                                                              {TaskType::kBpropTask, "bprop_task"},
                                                              {TaskType::kOpRunTask, "backend_task"}};
  return kTaskTypeMap.find(type)->second;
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

TimelineObj::TimelineObj(std::string name, std::__thread_id tid, uint64_t ts_start, uint64_t ts_end)
  : name_(std::move(name)), tid_(tid), ts_start_(ts_start), ts_end_(ts_end) {}

ThreadTimeline &ThreadTimeline::GetInstance() {
  static ThreadTimeline instance;
  return instance;
}

void ThreadTimeline::Init() {
  start_ = ThreadTimeline::GetTime();
}

void ThreadTimeline::Record(const TimelineObj &obj) {
  (void) timeline_datas_.emplace_back(obj);
}

void ThreadTimeline::Parse() {
  if (timeline_datas_.empty()) {
    return;
  }
  nlohmann::json out;
  for (auto &item: timeline_datas_) {
    nlohmann::json record_start;
    // TODO(caifubi): add op name.
    record_start[kStrName] = "task_" + item.name_;
    record_start[kStrPh] = GetPhString(kTimelinePh::kTimelineBegin);
    record_start[kStrPid] = std::to_string(getpid());
    record_start[kStrTid] = GetTaskType(item.tid_);
    record_start[kStrTs] = item.ts_start_ - start_;

    nlohmann::json record_end;
    record_end[kStrName] = "task_" + item.name_;
    record_end[kStrPh] = GetPhString(kTimelinePh::kTimelineEnd);
    record_end[kStrPid] = std::to_string(getpid());
    record_end[kStrTid] = GetTidString(item.tid_);
    record_end[kStrTs] = item.ts_end_ - start_;

    out.emplace_back(record_start);
    out.emplace_back(record_end);
  }
  DumpJson(out.dump());
  timeline_datas_.clear();
}

void ThreadTimeline::DumpJson(const std::string &json) const {
  std::string filename = "async_timeline.json";
  (void) Common::SaveStringToFile(filename, json);
}
}  // namespace pynative
}  // namespace mindspore

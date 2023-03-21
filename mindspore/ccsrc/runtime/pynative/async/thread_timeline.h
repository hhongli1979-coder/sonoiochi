//
// Created by jojo on 2023/3/21.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_THREAD_TIMELINE_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_THREAD_TIMELINE_H_

#include <thread>
#include <vector>
#include <unordered_map>
#include <mutex>
#include "utils/profile.h"
#include "utils/ms_utils.h"
#include "include/backend/visible.h"

namespace mindspore {
namespace pynative {
enum kTimelinePh { kTimelineBegin = 0, kTimelineEnd };
enum kTimelineTid { kPyTask = 0, kFpTask, kBpTask, kBackendTask };
struct BACKEND_EXPORT TimelineObj {
  TimelineObj(kTimelineTid tid, uint64_t ts_start, uint64_t ts_end);
  uint64_t id_;
  kTimelineTid tid_;
  uint64_t ts_start_;
  uint64_t ts_end_;
};

class BACKEND_EXPORT ThreadTimeline {
 public:
  static ThreadTimeline &GetInstance();
  static uint64_t GetTime();
  void Record(const TimelineObj &obj);
  void Parse();
  void Init();

 private:
  ThreadTimeline() = default;
  ~ThreadTimeline() = default;
  DISABLE_COPY_AND_ASSIGN(ThreadTimeline);

  void DumpJson(const std::string &json) const;

  std::unordered_map<kTimelineTid, std::vector<TimelineObj>> timeline_data_map_;
  uint64_t start_{0};
};
}  // namespace pynative
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_ASYNC_THREAD_TIMELINE_H_

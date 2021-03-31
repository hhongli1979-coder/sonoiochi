/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PS_SERVER_ITERATION_TIMER_H_
#define MINDSPORE_CCSRC_PS_SERVER_ITERATION_TIMER_H_

#include <chrono>
#include <atomic>
#include <thread>
#include <functional>
#include "ps/common/common.h"

namespace mindspore {
namespace ps {
class IterationTimer {
 public:
  IterationTimer() = default;
  ~IterationTimer() = default;

  void Start(const std::chrono::milliseconds &duration);
  void Stop();
  void SetTimeOutCallBack(TimeOutCb timeout_cb);
  // Judge whether current time is out of range of this IterationTimer.
  bool IsTimeOut(const std::chrono::milliseconds &time_stamp);
  bool IsRunning();

 private:
  std::atomic<bool> running_;
  std::function<void()> timeout_callback_;
  std::chrono::milliseconds end_time_;
  std::thread monitor_thread_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_ITERATION_TIMER_H_

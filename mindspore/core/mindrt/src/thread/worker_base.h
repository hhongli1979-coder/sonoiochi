/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_MINDRT_RUNTIME_WORK_BASE_
#define MINDSPORE_CORE_MINDRT_RUNTIME_WORK_BASE_

#include <atomic>
#include <functional>

#include "thread/threadlog.h"

namespace mindspore {
enum ThreadStatus {
  kThreadBusy = 0,  // busy, the thread is running task
  kThreadHeld = 1,  // held, the thread has been marked as occupied
  kThreadIdle = 2   // idle, the thread is waiting
};
constexpr float kMaxScale = 1.;
// used in scenarios with unequal division of task
// the parameters indicate the start and end coefficients
using Func = std::function<int(void *, int, float, float)>;
using Content = void *;
struct Task {
  Task(Func f, Content c) : func(f), content(c) {}
  Func func;
  Content content;
  std::atomic_int finished{0};
  std::atomic_int status{THREAD_OK};  // return status, RET_OK
};

class WorkerBase {
 public:
  WorkerBase() {}

  virtual ~WorkerBase() {}

  virtual int CreateThread() = 0;

  virtual void Active(Task *task, int task_num) = 0;

  virtual void Active() { return; }

  virtual bool RunLocalKernelTask() = 0;

  virtual bool available() { return true; }

  virtual void set_frequency(int frequency) { return; }

  virtual int frequency() { return 0; }

  virtual void SetMaxSpinCount(int max_spin_count) { return; }

  virtual void set_scale(float lhs_scale, float rhs_scale) {
    lhs_scale_ = lhs_scale;
    rhs_scale_ = rhs_scale;
  }

  virtual float lhs_scale() { return lhs_scale_; }

  virtual float rhs_scale() { return rhs_scale_; }

  std::thread::id thread_id() const { return thread_.get_id(); }

 protected:
  std::thread thread_;
  bool alive_{true};
  std::atomic<Task *> task_{nullptr};
  std::atomic_int task_id_{0};
  std::atomic_int status_{kThreadBusy};
  std::atomic_int active_num_{0};
  float lhs_scale_{0.0};
  float rhs_scale_{kMaxScale};
};
}  // namespace mindspore

#endif  // MINDSPORE_CORE_MINDRT_RUNTIME_WORK_BASE_

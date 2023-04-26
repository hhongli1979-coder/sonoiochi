/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/forward/forward_task.h"
#include "runtime/pynative/async/thread_timeline.h"

namespace mindspore {
namespace pynative {
ForwardTask::~ForwardTask() {
  py::gil_scoped_acquire acquire_gil;
  op_run_info_ = nullptr;
}

void ForwardTask::Run() {
  auto &profile = ThreadTimeline::GetInstance();
  auto start = ThreadTimeline::GetTime();
  run_func_(op_run_info_);
  auto end = ThreadTimeline::GetTime();
  profile.Record(TimelineObj(name(), std::this_thread::get_id(), kTimelineType::kTypeFpTask, start, end));
}

void ForwardTask::SetException(const std::exception_ptr &e) { op_run_info_->stub_output->SetException(e); }

ForwardTask2::~ForwardTask2() {
  py::gil_scoped_acquire acquire_gil;
  op_run_info_ = nullptr;
}

void ForwardTask2::Run() {
  auto &profile = ThreadTimeline::GetInstance();
  auto start = ThreadTimeline::GetTime();
  run_func_(op_run_info_);
  auto end = ThreadTimeline::GetTime();
  profile.Record(TimelineObj(name(), std::this_thread::get_id(), kTimelineType::kTypeFpTask2, start, end));
}

void ForwardTask2::SetException(const std::exception_ptr &e) { op_run_info_->stub_output->SetException(e); }
}  // namespace pynative
}  // namespace mindspore

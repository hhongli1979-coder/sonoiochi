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

#include "runtime/pynative/async/task.h"
#include "runtime/pynative/async/thread_timeline.h"

namespace mindspore {
namespace pynative {
void AsyncTask::RunWithProfile() {
  auto &profile = ThreadTimeline::GetInstance();
  auto start = ThreadTimeline::GetTime();
  Run();
  auto end = ThreadTimeline::GetTime();
  std::this_thread::get_id();
  profile.Record(TimelineObj(name_, kTimelineTid::kBackendTask, start, end));
}
}  // namespace pynative
}  // namespace mindspore

/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "runtime/pipeline/runtime_pipeline.h"
#include <memory>
#include "runtime/pipeline/async_hqueue.h"
#include "pybind_api/gil_scoped_long_running.h"

namespace mindspore {
namespace runtime {
RuntimePipeline &RuntimePipeline::GetInstance() {
  static RuntimePipeline instance;
  return instance;
}

RuntimePipeline::RuntimePipeline()
    : infer_queue_("infer_queue"), resize_queue_("resize_queue"), launch_queue_("launch_queue") {}

void RuntimePipeline::WaitAll() {
  // GilReleaseWithCheck gil_release;
  infer_queue_.Wait();
  resize_queue_.Wait();
  launch_queue_.Wait();
}

void RuntimePipeline::WorkerJoin() {
  infer_queue_.WorkerJoin();
  resize_queue_.WorkerJoin();
  launch_queue_.WorkerJoin();
}

void RuntimePipeline::SetSpin(bool spin) {
  // infer_queue_.SetSpin(spin);
  // resize_queue_.SetSpin(spin);
  // launch_queue_.SetSpin(spin);
  // launch_stage_->SetSpin(spin);
}

void RuntimePipeline::ChildAfterFork() {
  MS_LOG(DEBUG) << "RuntimePipeline reinitialize after fork start.";
  // AsyncHqueue::ChildAfterForkPre();
  infer_queue_.ChildAfterFork();
  resize_queue_.ChildAfterFork();
  launch_queue_.ChildAfterFork();
  MS_LOG(DEBUG) << "RuntimePipeline reinitialize after fork end.";
}

void RuntimePipeline::ParentBeforeFork() {
  WaitAll();
  // GilReleaseWithCheck gil_release;
  MS_LOG(DEBUG) << "ParentBeforeFork start";
  infer_queue_.ParentBeforeFork();
  resize_queue_.ParentBeforeFork();
  launch_queue_.ParentBeforeFork();
  MS_LOG(DEBUG) << "ParentBeforeFork end";
}
}  // namespace runtime
}  // namespace mindspore

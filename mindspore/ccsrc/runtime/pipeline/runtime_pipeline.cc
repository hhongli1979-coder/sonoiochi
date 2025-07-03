/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
    : infer_queue_(std::make_unique<AsyncLFQueue>("infer_queue")),
      resize_queue_(std::make_unique<AsyncLFQueue>("resize_queue")),
      launch_queue_(std::make_unique<AsyncLFQueue>("launch_queue")) {}

void RuntimePipeline::PauseAll() {
  infer_queue_->Pause();
  resize_queue_->Pause();
  launch_queue_->Pause();
}

void RuntimePipeline::ContinueAll() {
  infer_queue_->Continue();
  resize_queue_->Continue();
  launch_queue_->Continue();
}

void RuntimePipeline::WaitAll() {
  // GilReleaseWithCheck gil_release;
  infer_queue_->Wait();
  resize_queue_->Wait();
  launch_queue_->Wait();
}

void RuntimePipeline::WorkerJoin() {
  infer_queue_->WorkerJoin();
  resize_queue_->WorkerJoin();
  launch_queue_->WorkerJoin();
}

void RuntimePipeline::ChildAfterFork() {
  MS_LOG(DEBUG) << "RuntimePipeline reinitialize after fork start.";
  // AsyncHqueue::ChildAfterForkPre();
  if (infer_queue_ != nullptr) {
    (void)infer_queue_.release();
    infer_queue_ = std::make_unique<AsyncLFQueue>("infer_queue");
  }
  if (resize_queue_ != nullptr) {
    (void)resize_queue_.release();
    resize_queue_ = std::make_unique<AsyncLFQueue>("resize_queue");
  }
  if (launch_queue_ != nullptr) {
    (void)launch_queue_.release();
    launch_queue_ = std::make_unique<AsyncLFQueue>("launch_queue");
  }
  MS_LOG(DEBUG) << "RuntimePipeline reinitialize after fork end.";
}

void RuntimePipeline::ParentBeforeFork() {
  // WaitAll();
  WorkerJoin();
  // GilReleaseWithCheck gil_release;
  MS_LOG(DEBUG) << "ParentBeforeFork start";

  if (infer_queue_ != nullptr) {
    infer_queue_ = std::make_unique<AsyncLFQueue>("infer_queue");
  }
  if (resize_queue_ != nullptr) {
    resize_queue_ = std::make_unique<AsyncLFQueue>("resize_queue");
  }
  if (launch_queue_ != nullptr) {
    launch_queue_ = std::make_unique<AsyncLFQueue>("launch_queue");
  }
  // infer_queue_->ParentBeforeFork();
  // resize_queue_->ParentBeforeFork();
  // launch_queue_->ParentBeforeFork();
  MS_LOG(DEBUG) << "ParentBeforeFork end";
}
}  // namespace runtime
}  // namespace mindspore

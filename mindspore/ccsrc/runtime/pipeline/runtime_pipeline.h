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
#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_RUNTIME_PIPELINE_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_RUNTIME_PIPELINE_H_

#include <utility>
#include "utils/ms_utils.h"
#include "runtime/pipeline/visible.h"
#include "runtime/pipeline/async_rqueue.h"
#include "runtime/pipeline/async_hqueue.h"
#include "runtime/pipeline/async_hqueue_lf.h"

namespace mindspore {
namespace runtime {
class RUNTIME_PIPELINE_EXPORT RuntimePipeline {
 public:
  using AsyncHqueue = AsyncHqueueLF;
  static RuntimePipeline &GetInstance();

  AsyncHqueue &infer_queue() { return infer_queue_; }
  AsyncHqueue &resize_queue() { return resize_queue_; }
  AsyncHqueue &launch_queue() { return launch_queue_; }

  void SetSpin(bool spin);

  void WaitAll();

  void WorkerJoin();

  void ChildAfterFork();

  void ParentBeforeFork();

 private:
  RuntimePipeline();
  ~RuntimePipeline() = default;
  DISABLE_COPY_AND_ASSIGN(RuntimePipeline);

  AsyncHqueue infer_queue_;
  AsyncHqueue resize_queue_;
  AsyncHqueue launch_queue_;
};
}  // namespace runtime
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_RUNTIME_PIPELINE_H_

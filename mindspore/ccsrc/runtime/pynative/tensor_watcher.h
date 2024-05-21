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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_TENSOR_WATCHER_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_TENSOR_WATCHER_H_

#include <vector>
#include <memory>
#include <queue>
#include <map>
#include <string>
#include <set>
#include <utility>
#include "include/backend/kernel_graph.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "runtime/hardware/device_context.h"
#include "runtime/graph_scheduler/graph_scheduler.h"
#include "include/backend/visible.h"
#include "runtime/pipeline/task/device_task.h"
#include "runtime/pipeline/async_rqueue.h"

namespace mindspore::runtime {
class BACKEND_EXPORT TensorWatcher {
 public:
  static TensorWatcher &GetInstance();

  void Watch(const tensor::TensorPtr &tensor);

  void Detect();

 private:
  TensorWatcher();
  ~TensorWatcher();
  DISABLE_COPY_AND_ASSIGN(TensorWatcher);

  std::vector<tensor::TensorPtr> tensors_;
};
}  // namespace mindspore::runtime

#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PYNATIVE_TENSOR_WATCHER_H_

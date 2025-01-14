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
#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_BACKENDMANAGER_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_BACKENDMANAGER_H_

#include <memory>
#include <string>
#include <utility>
#include "include/utils/ms_utils.h"
#include "backend/common/backend_base.h"

namespace mindspore {
namespace backend {
class BACKEND_EXPORT BackendManager {
 public:
  static BackendManager &GetInstance() {
    static BackendManager instance{};
    return instance;
  }

  // The processing entry of graph building by the given backend.
  // The return value are the selected backend type and the built graph id.
  std::pair<BackendType, BackendGraphId> Build(const FuncGraphPtr &func_graph, const std::string &backend) {
    return {kInvalidBackend, 0};
  }

  // The processing entry of graph running by the backend_type and graph_id
  // which are generated through the graph Build interface above.
  RunningStatus Run(BackendType backend_type, BackendGraphId graph_id, const VectorRef &inputs, VectorRef *outputs) {
    return kRunningSuccess;
  }

 private:
  BackendManager() = default;
  ~BackendManager() = default;
  DISABLE_COPY_AND_ASSIGN(BackendManager);

  BackendBasePtr backends_[kInvalidBackend];
};
}  // namespace backend
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_BACKENDMANAGER_H_

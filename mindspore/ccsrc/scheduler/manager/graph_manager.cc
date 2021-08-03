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

#include "scheduler/manager/graph_manager.h"

namespace mindspore {
namespace scheduler {

void GraphManager::SplitGraph(const ResourcePtr &res, GraphSplitPolicy policy) {
  switch (policy) {
    case kSimpleSplitPolicy:
      graph_split_ = std::make_shared<SimpleGraphSplit>();
      break;
    case kOptimizeSplitPolicy:
      graph_split_ = std::make_shared<OptimizeGraphSplit>();
      break;
    default:
      MS_LOG(EXCEPTION) << "unsupported graph split policy: " << policy;
  }
  MS_EXCEPTION_IF_NULL(graph_split_);
  graphs_ = graph_split_->SplitGraph(res);
}

FuncGraphPtr GraphManager::GetGraph(const std::string &id) const {
  auto item = graphs_.find(id);
  if (item == graphs_.end()) {
    MS_LOG(EXCEPTION) << "find graph failed, id: " << id;
  }
  return item->second;
}

}  // namespace scheduler
}  // namespace mindspore

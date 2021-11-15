/**
* Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "cycle_breaker/cycle_breaker.h"

#include <memory>
#include <list>
#include <algorithm>

#include "utils/log_adapter.h"

namespace mindspore {
void CycleBreaker::BreakCycle() {
  std::list<std::shared_ptr<CycleNode>> cycle_nodes;
  std::transform(cycle_node_set_.begin(), cycle_node_set_.end(), std::back_inserter(cycle_nodes),
                 [](CycleNode *cycle_node) { return cycle_node->GetSharedPtr(); });

  for (auto &item : cycle_nodes) {
    item->ClearContent();
  }
  cycle_nodes.clear();

  if (!cycle_node_set_.empty()) {
    MS_LOG(ERROR) << "Num of " << cycle_node_set_.size() << " CycleNode still in use, please check.";
  }
}
}

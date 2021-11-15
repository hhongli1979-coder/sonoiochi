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

#ifndef MINDSPORE_MINDSPORE_CORE_UTILS_CYCLEBREAKER_H_
#define MINDSPORE_MINDSPORE_CORE_UTILS_CYCLEBREAKER_H_

#include <unordered_set>
#include <mutex>

#include "cycle_breaker/cycle_node.h"

namespace mindspore {
class CycleBreaker {
 public:
  CycleBreaker() = default;
  ~CycleBreaker() {
    BreakCycle();
    for (auto item : cycle_node_set_) {
      item->ResetBreaker();
    }
  }
  void CycleNodeRegister(CycleNode *ptr) {
//    std::lock_guard<std::mutex> set_lock(set_mutex_);
    cycle_node_set_.emplace(ptr);
  }
  void CycleNodeUnregister(CycleNode *ptr) {
//    std::lock_guard<std::mutex> set_lock(set_mutex_);
    cycle_node_set_.erase(ptr);
  }
  void BreakCycle();

 private:
  std::unordered_set<CycleNode*> cycle_node_set_;
//  std::mutex set_mutex_;
};
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CORE_UTILS_CYCLEBREAKER_H_

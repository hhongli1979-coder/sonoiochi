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

#include "cycle_breaker/cycle_breaker_mgr.h"
#include "utils/log_adapter.h"

namespace mindspore {
std::unordered_map<void *, std::shared_ptr<CycleBreaker> > CycleBreakerMgr::cycle_breaker_map_;
std::shared_ptr<CycleBreaker> CycleBreakerMgr::cur_breaker_;
void CycleBreakerMgr::UnregisterTopRes(void *res) {
  auto iter = cycle_breaker_map_.find(res);
  if (iter != cycle_breaker_map_.end()) {
    iter->second->BreakCycle();
    cycle_breaker_map_.erase(res);
  } else {
    MS_LOG(ERROR) << "UnregisterTopRes failed for res:" << res;
  }

  if (res == cur_breaker_.get()) {
    cur_breaker_ = nullptr;
  }
}
}  // namespace mindspore
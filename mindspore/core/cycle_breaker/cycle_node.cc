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

#include "cycle_breaker/cycle_node.h"

#include "cycle_breaker/cycle_breaker_mgr.h"

namespace mindspore {
CycleNode::CycleNode() {
  break_ = CycleBreakerMgr::cur_breaker().get();
  if (break_) {
    break_->CycleNodeRegister(this);
  }
}

CycleNode::~CycleNode() {
  if (break_ != nullptr) {
    break_->CycleNodeUnregister(this);
  }
}
}  // namespace mindspore

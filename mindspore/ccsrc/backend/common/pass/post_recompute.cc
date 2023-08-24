/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "post_recompute.h"
#include <algorithm>
#include <vector>
#include "include/common/utils/anfalgo.h"
#include "utils/ms_context.h"
#include "include/common/debug/anf_ir_dump.h"

namespace mindspore {
namespace opt {

bool PostRecompute::Run(const FuncGraphPtr &graph) {
  if (!MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_AUTO_RECOMPUTE)) {
    return true;
  }
  // auto orders = graph->GetOrderedCnodes();
  // std::vector<CNodePtr> node_list(orders.cbegin(), orders.cend());
  return true;
}
}  // namespace opt
}  // namespace mindspore

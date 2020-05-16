/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_SESSION_ASCEND_CONTROL_PARSER_H
#define MINDSPORE_CCSRC_SESSION_ASCEND_CONTROL_PARSER_H

#include <memory>
#include <map>
#include "session/kernel_graph.h"
#include "utils/base_ref.h"
#include "utils/contract.h"

namespace mindspore {
namespace session {

class AscendControlParser {
 public:
  static NotNull<KernelGraphPtr> ConstructKernelGraph(NotNull<const FuncGraphPtr &> func_graph, uint32_t start_graph_id,
                                                      NotNull<std::map<FuncGraphPtr, KernelGraphPtr> *> memo);

 private:
};

}  // namespace session
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_SESSION_ASCEND_CONTROL_PARSER_H

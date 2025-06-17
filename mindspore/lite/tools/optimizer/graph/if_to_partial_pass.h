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

#ifndef IF_TO_PARTIAL_PASS_H
#define IF_TO_PARTIAL_PASS_H

#include <string>
#include <vector>
#include <unordered_map>
#include <deque>
#include <set>
#include "schema/inner/model_generated.h"
#include "include/backend/optimizer/pass.h"

namespace mindspore::opt {
class IfToPartialPass : public Pass {
 public:
  IfToPartialPass() : Pass("if_to_partial_pass") {}
  ~IfToPartialPass() override = default;
  bool Run(const FuncGraphPtr &fg) override;

 private:
  int ColloctIfNodes(const FuncGraphPtr &fg, std::set<AnfNodePtr> *control_flow_node);

  // process if
  int CreateIfPartialNodeExternalInputs(const CNodePtr &if_cnode, const FuncGraphPtr &partial_fg,
                                        std::vector<AnfNodePtr> *then_partial_cnode_inputs);
  int CreateIfPartialNode(const FuncGraphPtr &fg, const size_t &index, const CNodePtr &if_cnode,
                          CNodePtr *then_partial_cnode);
  int CreateIfThenPartialNode(const FuncGraphPtr &main_fg, const CNodePtr &if_cnode, CNodePtr *then_partial_cnode);
  int CreateIfElsePartialNode(const FuncGraphPtr &main_fg, const CNodePtr &if_cnode, CNodePtr *else_partial_cnode);
  int ProcessIfOp(const FuncGraphPtr &fg, const std::set<AnfNodePtr> &if_nodes);

  int ProcessControlOp(const FuncGraphPtr &fg);

  const size_t kCNodePrimIndex = 0;
  const size_t kCNodeFirstInputIndex = 1;
  const size_t kCNodeSecondInputIndex = 2;

  const size_t kGetItemInputSize = 3;
  const size_t kPartialFirstInputSize = 2;

  const size_t kWhileMinInputSize = 3;
  const size_t kWhileCondIndex = 1;
  const size_t kWhileBodyIndex = 2;

  const size_t kIfMinInputSize = 4;
  const size_t kIfThenIndex = 1;
  const size_t kIfElseIndex = 2;
  const size_t kIfCondIndex = 3;

  std::deque<FuncGraphPtr> to_process_q{};
};
}  // namespace mindspore::opt

#endif  // IF_TO_PARTIAL_PASS_H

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

#ifndef MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_DETACH_BACKWARD_H_
#define MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_DETACH_BACKWARD_H_

#include <set>
#include <vector>
#include "ir/manager.h"

namespace mindspore {
namespace parallel {
class DetachBackward {
 public:
  DetachBackward(const FuncGraphManagerPtr &manager) : manager_(manager) {}
  virtual ~DetachBackward() = default;
  void Init();
  void Run();

 private:
  std::vector<size_t> DetachDxAndDwGraph(
    const FuncGraphPtr &fg, bool is_dw_fg, const CNodePtr &partial_cnode, std::vector<AnfNodePtr> *new_partial_inputs);
  void HandleClosureGraph(const FuncGraphPtr &fg);
  CNodePtr CreateDwCallNode(const NodeUsersMap &node_users_map, const CNodePtr &dx_call_node, const CNodePtr &closure_call_node, std::vector<size_t> dw_index);
  void HandleDataDependency(const std::vector<size_t> &dw_index, const FuncGraphPtr &fg);
  std::vector<size_t> HandleBwdGraphOutputs(const std::vector<AnfNodePtr> &dx_out_inputs, const std::vector<AnfNodePtr> &dw_out_inputs,
                             bool is_dw_fg, const FuncGraphPtr &fg, const std::vector<AnfNodePtr> &parameters);
  AnfNodePtr CreateTupleGetItem(const FuncGraphPtr &fg, const AnfNodePtr &node, int64_t index);
  AnfNodePtr CreateMakeTuple(const FuncGraphPtr &fg, const std::vector<AnfNodePtr> &inputs);
  FuncGraphManagerPtr manager_;
  std::set<FuncGraphPtr> closure_graphs_;
};

}  // namespace parallel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_PARALLEL_PIPELINE_TRANSFORMER_DETACH_BACKWARD_H_

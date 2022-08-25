/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_NODE_MODIFY_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_NODE_MODIFY_H_

#include <tuple>
#include <utility>
#include "base/base.h"
#include "ir/anf.h"
#include "utils/hash_map.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace opt {
class FFTSNodeModify {
 public:
  FFTSNodeModify(int64_t scope_id, AnfNodePtrList scope_nodes)
      : scope_id_(scope_id), scope_nodes_(std::move(scope_nodes)) {}
  ~FFTSNodeModify() = default;

  void BuildAndReplaceWithFFTSNode(const KernelGraphPtr &graph);

 private:
  void ExtendScopeNodes(const FuncGraphPtr &graph, const FuncGraphManagerPtr &manager);

  void ExtendDepend(const AnfNodePtr &node, const FuncGraphManagerPtr &manager, AnfNodePtrList *scope_nodes);

  AnfNodePtrList CheckAndReorderUpdateStates(const AnfNodePtrList &update_state_nodes);

  void CheckIntermediateUpdateStateInput(const AnfNodePtrList &reorder_update_states);

  void ConstructUpdateStatesInOutScope(const FuncGraphPtr &graph, const FuncGraphManagerPtr &manager,
                                       const AnfNodePtrList &reorder_update_states, AnfNodePtrList *scope_nodes);

  void ExtendUpdateStates(const FuncGraphPtr &graph, const FuncGraphManagerPtr &manager,
                          const AnfNodePtrList &update_state_nodes, AnfNodePtrList *scope_nodes);

  bool CheckCircle(const FuncGraphPtr &orig_graph, const AnfNodePtrList &orig_inputs);

  std::tuple<AnfNodePtrList, AnfNodePtrList, AnfNodePtrList, AnfNodePtrList> GetInputOutputList(
    const KernelGraphPtr &orig_graph, const FuncGraphManagerPtr &manager);

  AnfNodePtr CreateSubGraphInputNode(const KernelGraphPtr &graph, const AnfNodePtr &orig_node, size_t input_idx);

  AnfNodePtr CreateFFTSStubOutput(const KernelGraphPtr &graph, const AnfNodePtr &orig_node, size_t output_idx);

  FuncGraphPtr BuildFFTSSubGraph(const AnfNodePtrList &subgraph_inputs, const AnfNodePtrList &orig_outputs,
                                 const FuncGraphManagerPtr &manager);

  CNodePtr CreateFFTSNode(const KernelGraphPtr &orig_graph, const FuncGraphPtr &sub_graph,
                          const AnfNodePtrList &orig_inputs, const AnfNodePtrList &orig_outputs);

  void SetKernelBuildInfoForFFTSNode(const AnfNodePtr &node, const AnfNodePtrList &orig_inputs,
                                     const AnfNodePtrList &orig_outputs);

  void ReplaceWithFFTSNode(const FuncGraphPtr &orig_graph, const FuncGraphManagerPtr &manager,
                           const AnfNodePtr &ffts_node, const AnfNodePtrList &output_list);

  int64_t scope_id_;
  AnfNodePtrList scope_nodes_;
  HashMap<AnfNodePtr, AnfNodePtr> subgraph_node_representation_;
  // record last update state in scope to add depend to ffts subgraph output later
  AnfNodePtr last_us_in_scope_ = nullptr;
  // record next update state not in scope to add FFTSOp to its input later
  AnfNodePtr next_us_not_in_scope_ = nullptr;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_NODE_MODIFY_H_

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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTS_OPTIMIZER_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTS_OPTIMIZER_H_
#include <vector>
#include <string>
#include <utility>
#include "utils/hash_map.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype.h"
#include "ir/primitive.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace opt {
class FFTSOptimizer {
 public:
  void TransSubGraphToFFTSOp(const KernelGraphPtr &orig_graph);

  void AddScopeIdForConvReluStub(const KernelGraphPtr &orig_graph);

  void AddScopeIdForAllStub(const KernelGraphPtr &orig_graph);

 private:
  mindspore::HashMap<int64_t, AnfNodePtrList> GetScopeNodes(const FuncGraphPtr &graph);

  std::tuple<KernelGraphPtr, AnfNodePtrList, AnfNodePtrList, HashMap<AnfNodePtr, AnfNodePtr>>
  BuildFFTSSubGraphWithNodes(const KernelGraphPtr &orig_graph, const AnfNodePtrList &scope_nodes);

  AnfNodePtr CreateFFTSOp(const FuncGraphPtr &orig_graph, const FuncGraphPtr &sub_graph,
                          const AnfNodePtrList &orig_inputs, const AnfNodePtrList &orig_outputs,
                          const HashMap<AnfNodePtr, AnfNodePtr> &orig_subgraph_node_map, uint32_t scope_id);

  void ReplaceWithFFTSOp(const FuncGraphPtr &orig_graph, const AnfNodePtr &ffts_op, const AnfNodePtrList &orig_outputs);

  AnfNodePtrList GetScopeNodesOrigOutputList(const KernelGraphPtr &orig_graph, const AnfNodePtrList &scope_nodes);

  AnfNodePtrList BuildSubGraphNodesWithOrigInputListReturn(const AnfNodePtrList &scope_nodes,
                                                           const KernelGraphPtr &sub_graph,
                                                           HashMap<AnfNodePtr, AnfNodePtr> *orig_subgraph_node_map);
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTS_OPTIMIZER_H_
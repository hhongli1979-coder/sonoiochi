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
  void SetKernelBuildInfoForFFTSNode(const AnfNodePtr &node, const AnfNodePtrList &orig_inputs,
                                     const AnfNodePtrList &orig_outputs);

  AnfNodePtr CreateFFTSNode(const FuncGraphPtr &orig_graph, const FuncGraphPtr &sub_graph,
                            const AnfNodePtrList &orig_inputs, const AnfNodePtrList &orig_outputs);

  std::tuple<KernelGraphPtr, AnfNodePtrList, AnfNodePtrList> BuildFFTSSubGraphWithNodes(const KernelGraphPtr &graph);

  AnfNodePtr RefSubGraphNodeInput(const AnfNodePtr &input_node, const KernelGraphPtr &sub_graph,
                                  AnfNodePtrList *orig_inputs);

  AnfNodePtrList GetSubGraphOutputList(const KernelGraphPtr &graph, const KernelGraphPtr &sub_graph);

  AnfNodePtrList CreateSubGraphInputListAndNodeList(const KernelGraphPtr &sub_graph);

  AnfNodePtr CreateSubGraphInputNode(const KernelGraphPtr &sub_graph, const AnfNodePtr &orig_node, size_t input_idx);

  void ReplaceWithFFTSNode(const FuncGraphPtr &orig_graph, const AnfNodePtr &ffts_node,
                           const AnfNodePtrList &orig_outputs);

  int64_t scope_id_;
  AnfNodePtrList scope_nodes_;
  HashMap<AnfNodePtr, AnfNodePtr> subgraph_node_representation_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_FFTS_NODE_MODIFY_H_

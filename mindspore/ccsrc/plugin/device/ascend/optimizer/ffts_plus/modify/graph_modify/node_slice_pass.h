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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_NODE_SLICE_PASS_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_NODE_SLICE_PASS_H_

#include <vector>
#include "backend/common/optimizer/optimizer.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"

namespace mindspore {
namespace opt {
class NodeSlicePass : public PatternProcessPass {
 public:
  explicit NodeSlicePass(const FFTSKnowledgeLibPtr &knowledge_lib,
                         const HashMap<AnfNodePtr, NodeSliceInfoPtr> &node_slice_info_map, bool multigraph = true)
      : PatternProcessPass("node_slice_pass", multigraph),
        knowledge_lib_(knowledge_lib),
        node_slice_info_map_(node_slice_info_map) {}
  ~NodeSlicePass() override = default;
  const BaseRef DefinePattern() const override;
  const AnfNodePtr Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const override;

 private:
  std::vector<AnfNodePtrList> GetInputSliceNodesWithPhonySplit(const CNodePtr &node, const KernelGraphPtr &graph,
                                                               size_t slice_num,
                                                               const NodeSliceInfoPtr &slice_info) const;
  void SetAbstractAndScopeForSliceNode(const CNodePtr &orig_node, const AnfNodePtr &slice_node,
                                       const NodeSliceInfoPtr &slice_info, size_t slice_idx) const;
  void KernelSelectForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node) const;
  void SetPreCompileInfoForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node) const;
  void SetThreadSliceInfoForSliceNodes(const CNodePtr &node, const std::vector<AnfNodePtr> &slice_nodes,
                                       const NodeSliceInfoPtr &slice_info) const;
  void TransferUpdateState(const CNodePtr &orig_node, const FuncGraphPtr &graph,
                           const std::vector<AnfNodePtr> &slice_nodes) const;
  AnfNodePtr GetOutputWithPhonyConcat(const CNodePtr &node, const KernelGraphPtr &graph,
                                      const std::vector<AnfNodePtr> &slice_nodes,
                                      const NodeSliceInfoPtr &slice_info) const;

  FFTSKnowledgeLibPtr knowledge_lib_;
  HashMap<AnfNodePtr, NodeSliceInfoPtr> node_slice_info_map_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_NODE_SLICE_PASS_H_

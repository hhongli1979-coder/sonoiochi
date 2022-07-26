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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_GRAPH_MODIFY_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_GRAPH_MODIFY_H_

#include <vector>
#include <utility>
#include "ir/anf.h"
#include "utils/hash_map.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/ffts_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/cut_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/knowledge_lib/ffts_knowledge_lib.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/cut_plan/ffts_cut_plan.h"

namespace mindspore {
namespace opt {
class GraphModify {
 public:
  GraphModify(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib,
              const FFTSCutPlanInfo &cut_plan_info);
  ~GraphModify() = default;

  void ModifyGraph();

 private:
  bool CheckNodeInfo(const FFTSNodeInfo &node_info, const AnfNodePtr &node);
  void GetAutoAndManualNodes(std::vector<CNodePtr> *auto_nodes, std::vector<CNodePtr> *manual_nodes);
  void GetAutoAndManualNodesWithBackwardSort(std::vector<CNodePtr> *auto_nodes, std::vector<CNodePtr> *manual_nodes);
  // for SliceGraphNodes
  void SliceNode(const CNodePtr &node, const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib);
  bool GetInputSliceNodes(const CNodePtr &node, const KernelGraphPtr &graph, size_t slice_num,
                          const NodeSliceInfoPtr &slice_info, std::vector<AnfNodePtrList> *input_slice_nodes);
  void SliceNodeWithPhony(const CNodePtr &node, const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib);
  bool GetInputSliceNodesWithPhony(const CNodePtr &node, const KernelGraphPtr &graph, size_t slice_num,
                                   const NodeSliceInfoPtr &slice_info, std::vector<AnfNodePtrList> *input_slice_nodes);
  void ReplaceOutputWithPhony(const CNodePtr &node, const KernelGraphPtr &graph,
                              const std::vector<AnfNodePtr> &slice_nodes, const NodeSliceInfoPtr &slice_info);
  void SetAbstractAndScopeForSliceNode(const CNodePtr &orig_node, const AnfNodePtr &slice_node,
                                       const NodeSliceInfoPtr &slice_info, size_t slice_idx);
  void KernelSelectForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node);
  void SetPreCompileInfoForSliceNode(const CNodePtr &orig_node, const CNodePtr &slice_node);
  void SetThreadSliceInfoForSliceNodes(const CNodePtr &node, const std::vector<AnfNodePtr> &slice_nodes,
                                       const NodeSliceInfoPtr &slice_info, const FFTSKnowledgeLibPtr &knowledge_lib,
                                       bool is_first_node);
  void SliceGraphNodes(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib);

  KernelGraphPtr graph_;
  FFTSKnowledgeLibPtr knowledge_lib_;
  FFTSCutPlanInfo cut_plan_info_map_;
  HashMap<AnfNodePtr, NodeSliceInfoPtr> node_slice_info_map_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_GRAPH_MODIFY_H_

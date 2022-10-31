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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/graph_modify.h"
#include <vector>
#include <set>
#include <string>
#include <memory>
#include <functional>
#include "utils/anf_utils.h"
#include "ir/graph_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "backend/common/optimizer/helper.h"
#include "backend/common/optimizer/pass_manager.h"
#include "backend/common/optimizer/optimizer.h"
#include "backend/common/pass/getitem_tuple.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/phony_node.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/shape_transform.h"
#include "plugin/device/ascend/optimizer/ffts_plus/checker/checker.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_util.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/eliminate_phony_node_pass.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/node_slice_pass.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/insert_depend_by_dependency.h"

namespace mindspore {
namespace opt {
GraphModify::GraphModify(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib,
                         const FFTSCutPlanInfo &cut_plan_info) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(knowledge_lib);
  graph_ = graph;
  knowledge_lib_ = knowledge_lib;
  cut_plan_info_map_ = cut_plan_info;
}

void GraphModify::ModifyGraph() {
  std::vector<CNodePtr> auto_nodes;
  std::vector<CNodePtr> manual_nodes;
  GetAutoAndManualNodesWithBackwardSort(&auto_nodes, &manual_nodes);
  // infer slice shape
  auto infer_shape = std::make_shared<InferShape>();
  infer_shape->InferShapeForFFTS(graph_, manual_nodes, knowledge_lib_, cut_plan_info_map_, &node_slice_info_map_);
  // slice nodes
  SliceGraphNodes(graph_, knowledge_lib_);
}

void GraphModify::GetAutoAndManualNodes(std::vector<CNodePtr> *auto_nodes, std::vector<CNodePtr> *manual_nodes) const {
  if (auto_nodes == nullptr || manual_nodes == nullptr) {
    return;
  }

  const auto &node_list = TopoSort(graph_->get_return());
  for (auto &node : node_list) {
    if (!node->isa<CNode>()) {
      continue;
    }
    FFTSNodeInfo node_info;
    if (!knowledge_lib_->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
      continue;
    }
    if (!CheckKnowledgeLibNodeInfo(node_info, node)) {
      continue;
    }
    if (cut_plan_info_map_.find(node->fullname_with_scope()) == cut_plan_info_map_.end()) {
      continue;
    }
    if (node_info.ffts_mode == ThreadMode::kThreadAuto) {
      auto_nodes->push_back(node->cast<CNodePtr>());
    } else if (node_info.ffts_mode == ThreadMode::kThreadManual) {
      manual_nodes->push_back(node->cast<CNodePtr>());
    }
  }
}

void GraphModify::GetAutoAndManualNodesWithBackwardSort(std::vector<CNodePtr> *auto_nodes,
                                                        std::vector<CNodePtr> *manual_nodes) const {
  GetAutoAndManualNodes(auto_nodes, manual_nodes);
  std::reverse(auto_nodes->begin(), auto_nodes->end());
  std::reverse(manual_nodes->begin(), manual_nodes->end());
}

void GraphModify::SliceGraphNodes(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(knowledge_lib);
  MS_LOG(INFO) << "FFTSPlus start slice nodes for graph " << graph->graph_id() << ".";
  auto optimizer = std::make_shared<GraphOptimizer>();
  auto ffts_modify_pm = std::make_shared<PassManager>("ffts_modify");
  ffts_modify_pm->AddPass(std::make_shared<NodeSlicePass>(knowledge_lib_, node_slice_info_map_));
  ffts_modify_pm->AddPass(std::make_shared<GetitemTuple>());
  ffts_modify_pm->AddPass(std::make_shared<EliminatePhonyNode>());
  ffts_modify_pm->AddPass(std::make_shared<GetitemTuple>());
  ffts_modify_pm->AddPass(std::make_shared<InsertDependByDependency>(knowledge_lib_, node_slice_info_map_));
  optimizer->AddPassManager(ffts_modify_pm);
  (void)optimizer->Optimize(graph);
  graph->SetExecOrderByDefault();
  MS_LOG(INFO) << "FFTSPlus end slice nodes for graph " << graph->graph_id() << ".";
}
}  // namespace opt
}  // namespace mindspore

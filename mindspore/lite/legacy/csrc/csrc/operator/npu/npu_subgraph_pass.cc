/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "csrc/operator/npu/npu_subgraph_pass.h"
#include "csrc/operator/npu/npu_subgraph_node.h"
#include "npu_model_manager.h"

namespace mindspore {
namespace predict_c {
int NPUSubgraphPass::Run(SubGraph *graph, const SubGraphDef *subGraphDef, const InnerContext *ctx) {
  if (graph == nullptr) {
    MS_LOGE("param is null");
    return RET_ERROR;
  }

  auto npuModelMgr = NpuModelMgr::GetInstance();
  auto npuSubGraphs = GetNpuSubGraph(graph);
  MS_LOGI("DEBUG npuSubGraphs.size() %zu", npuSubGraphs.size());
  Vector<Node *> nodes;
  Vector<Unique_ptr<SubGraphModel>> submodels;
  auto client = npuModelMgr->CreateAIModelManagerClient();
  for (int i = 0; i < npuSubGraphs.size(); i++) {
    auto npuNodes = npuSubGraphs[i];
    if (npuNodes.empty()) {
      continue;
    }
    auto npuGraphNode = npuModelMgr->BuildNpuGraphNode(graph, npuNodes, ctx, client);
    if (npuGraphNode == nullptr) {
      MS_LOGE("BuildNpuGraphNode return nullptr");
      return RET_ERROR;
    }
    graph->DeleteNodes(npuNodes);
    submodels.emplace_back(npuGraphNode);
    if (submodels.size() == MaxModelNumPerClient) {
      auto status = npuModelMgr->SetNpuGraphNodesExecEnv(submodels, client);
      if (status != RET_OK) {
        MS_LOGE("SetNpuGraphNodesExecEnv failed: %d", status);
        return status;
      }
      //TOOD: add to graph
      client = npuModelMgr->CreateAIModelManagerClient();
      submodels.clear();
    }
    nodes.emplace_back(npuGraphNode->npuGraphNode_);
    MS_LOGI("add npu graph node succ,%s", nodes.back()->ID().c_str());
  }
  auto status = npuModelMgr->SetNpuGraphNodesExecEnv(submodels, client);
  if (status != RET_OK) {
    MS_LOGE("SetNpuGraphNodesExecEnv failed: %d", status);
    return status;
  }
  graph->AddNodes(nodes);
  if (nodes.size() > 0) {
    auto npuGraphNode = static_cast<NPUGraphNode *>(nodes[0]);
    graph->set_hiaiModelManagerClient(npuGraphNode->GetHiaiModelManagerClient());
  }

  MS_LOGI("run npu subgraph pass succ");
  return RET_OK;
}

Vector<Vector<Node *>> NPUSubgraphPass::GetNpuSubGraph(SubGraph *graph) {
  auto nodes = graph->TopologicalSort();
  Vector<Vector<Node *>> subgraphs;

  Vector<Node *> newsubGraph;
  MS_LOGI("nodes.size() %zu", nodes.size());
  for (auto node : nodes) {
    if (node == nullptr) {
      continue;
    }
    if (!IsNpuNode(node)) {
      MS_LOGD("cpu node %s", node->ID().c_str());
      if (!newsubGraph.empty()) {
        subgraphs.push_back(newsubGraph);
        newsubGraph.clear();
      }
      continue;
    }
    MS_LOGD("add npu node %s", node->ID().c_str());
    newsubGraph.push_back(node);
  }
  if (!newsubGraph.empty()) {
    subgraphs.push_back(newsubGraph);
    newsubGraph.clear();
  }
  return subgraphs;
}

bool NPUSubgraphPass::IsNpuNode(Node *node) {
  if (node == nullptr) {
    return false;
  }
  if (node->OpArch() == kNPU) {
    return true;
  }
  return false;
}
}  // namespace predict_c
}  // namespace mindspore

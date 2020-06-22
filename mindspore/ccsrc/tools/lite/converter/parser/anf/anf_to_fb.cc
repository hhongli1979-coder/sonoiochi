/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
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

#include <mindspore/ccsrc/pipeline/static_analysis/abstract_value.h>
#include "anf_to_fb.h"
#include "anf_node_parser_registry.h"
#include "ir/lite/param_value_minnie.h"
#include "ir/param_value_py.h"
#include "ir/primitive.h"

namespace mindspore::lite {
int AnfToFb::Convert(mindspore::FuncGraph &funcGraph, GraphDefT *graph) {
  auto cnodes = funcGraph.GetOrderedCnodes();
  for (const auto &cnode : cnodes) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    std::string opType = primitive->name();
    auto nodeParser = AnfNodeParserRegistry::GetInstance()->GetNodeParser(opType);
    if (nodeParser == nullptr) {
      return 1;
    }
    auto node = std::make_unique<NodeDefT>();
    node->name = cnode->fullname_with_scope();
    node->fmkType = FmkType_MS;
    std::vector<NodeDefT *> outputs;
    nodeParser->Parse(cnode, node.get(), &outputs);
    SetOpInputNode(cnode, graph, node.get());
    SetOpOutputNode(outputs, graph, node.get());
    graph->nodes.emplace_back(std::move(node));
  }
  graph->inputIndex = {0};
  graph->outputIndex = {2};
  return 0;
}

void AnfToFb::SetOpInputNode(CNodePtr cnode, GraphDefT *graph, NodeDefT *fbNode) {
  if (cnode->inputs().size() <= 1) {
    return;
  }
  std::string cnodeName = GetCNodePrimitive(cnode->cast<CNodePtr>())->name();
  for (int i = 1; i < (int)cnode->inputs().size(); i++) {
    auto inputNode = cnode->input(i);
    if (inputNode->isa<CNode>()) {
      std::string inputName = inputNode->fullname_with_scope();
      if (nodeIdMap.find(inputName) != nodeIdMap.end()) {
        fbNode->inputIndex.emplace_back(nodeIdMap[inputName]);
      }
    } else if (inputNode->isa<Parameter>()) {
      auto paramNode = inputNode->cast<ParameterPtr>();
      if (paramNode->name().empty()) {
        paramNode->set_name(cnodeName + "_i:" + std::to_string(i-1));
      }
      if (nodeIdMap.find(paramNode->name()) != nodeIdMap.end()) {
        fbNode->inputIndex.emplace_back(nodeIdMap[paramNode->name()]);
        continue;
      }
      auto paramFbNode = std::make_unique<NodeDefT>();
      paramFbNode->name = paramNode->fullname_with_scope();
      paramFbNode->fmkType = FmkType_MS;
      paramFbNode->nodeType = NodeType_ANODE;
      auto paramTensor = std::make_unique<TensorDefT>();
      auto abstract = std::dynamic_pointer_cast<abstract::AbstractTensor>(paramNode->abstract());
      if (abstract != nullptr) {
        paramTensor->dims = abstract->shape()->shape();
      }
      auto paramValue = std::dynamic_pointer_cast<ParamValuePy>(paramNode->default_param());
      if (paramValue != nullptr) {
        auto paramArray = (py::array)paramValue->value();
        paramTensor->data.resize(paramArray.size());
        memcpy(paramTensor->data.data(), paramArray.data(), paramArray.size());
      }
      paramFbNode->value.emplace_back(std::move(paramTensor));
      nodeIdMap[paramFbNode->name] = graph->nodes.size();
      fbNode->inputIndex.emplace_back(graph->nodes.size());
      graph->nodes.emplace_back(std::move(paramFbNode));
    }
  }
}

void AnfToFb::SetOpOutputNode(std::vector<NodeDefT *> outputNodes, GraphDefT *graph, NodeDefT *cnode) {
  std::string cnodeName = cnode->name;
  if (!outputNodes.empty()) {
    int i = 0;
    for (auto outputNode : outputNodes) {
      std::string name = cnodeName + "_o:" + std::to_string(i);
      nodeIdMap[name] = graph->nodes.size();
      cnode->outputIndex.emplace_back(graph->nodes.size());
      graph->nodes.emplace_back(outputNode);
      i++;
    }
    return;
  }
  auto msTensor = new TensorDefT();
  auto outputNode = new NodeDefT();
  outputNode->name = cnodeName + "_o";
  outputNode->value.emplace_back(msTensor);
  outputNode->fmkType = FmkType_MS;
  outputNode->nodeType = NodeType_ANODE;
  cnode->outputIndex.emplace_back(graph->nodes.size());
  nodeIdMap[cnodeName] = graph->nodes.size();
  graph->nodes.emplace_back(outputNode);
}

int RunAnfToFb(FuncGraph &funcGraph, GraphDefT *graph) {
  AnfToFb anfToFb;
  int ret = anfToFb.Convert(funcGraph, graph);
  return ret;
}
}  // namespace mindspore::lite

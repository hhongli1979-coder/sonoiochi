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

#include "tools/converter/anf_to_fb/anf_to_fb.h"
#include "pipeline/static_analysis/abstract_base.h"
#include "anf_node_parser_registry.h"
#include "src/param_value_lite.h"
#include "ir/primitive_base.h"
#include "src/anf_importer/primitive_value.h"

namespace mindspore::lite {
schema::MetaGraphT *AnfToFb::Convert(const FuncGraphPtr &funcGraph) {
  auto cnodes = funcGraph->GetOrderedCnodes();
  auto subGraph = std::make_unique<schema::MetaGraphT>();
  for (const auto &cnode : cnodes) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    std::string opType = primitive->name();
    if (opType == "return") {
      // set graph outputs tensors
      auto inputNode = cnode->input(1);
      if (inputNode->isa<CNode>()) {
        std::string inputName = inputNode->fullname_with_scope();
        auto graphOutput = nodeIdMap[inputName];
        subGraph->outputIndex.emplace_back(graphOutput);
      }
      break;
    }

    auto nodeParser = AnfNodeParserRegistry::GetInstance()->GetNodeParser(opType);
    if (nodeParser == nullptr) {
      MS_LOG(ERROR) << "Find op parser failed, opType: " << opType;
      return nullptr;
    }
    auto node = std::make_unique<schema::CNodeT>();
    node->name = cnode->fullname_with_scope();
    node->nodeType = schema::NodeType_CNode;
    std::vector<schema::TensorT *> outputs;
    nodeParser->Parse(cnode, node.get(), &outputs);
    SetOpInputNode(cnode, subGraph.get(), node.get());
    SetOpOutputNode(outputs, subGraph.get(), node.get());
    subGraph->nodes.emplace_back(std::move(node));
  }
  // set graph input tensors
  for (auto node : graphInputNodes) {
    for (auto input : node->inputIndex) {
      auto tensor = subGraph->allTensors[input].get();
      if (tensor->data.empty()) {
        tensor->nodeType = schema::NodeType_Parameter;
        // tensor->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
        subGraph->inputIndex.emplace_back(input);
      }
    }
  }
  return subGraph.release();
}

schema::MetaGraphT *AnfToFb::Convert2(const FuncGraphPtr &funcGraph) {
  auto cnodes = funcGraph->GetOrderedCnodes();
  auto subGraph = std::make_unique<schema::MetaGraphT>();
  for (const auto &cnode : cnodes) {
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive != nullptr && primitive->name() == "return") {
      // set graph outputs tensors
      auto inputNode = cnode->input(1);
      if (inputNode->isa<CNode>()) {
        std::string inputName = inputNode->fullname_with_scope();
        auto graphOutput = nodeIdMap[inputName];
        subGraph->outputIndex.emplace_back(graphOutput);
      }
      break;
    }

    auto primitive_value = GetValueNode<std::shared_ptr<PrimitiveValue>>(cnode->input(0));
    auto node = std::make_unique<schema::CNodeT>();
    node->name = cnode->fullname_with_scope();
    node->nodeType = schema::NodeType_CNode;
    node->primitive = std::unique_ptr<schema::PrimitiveT>(primitive_value->GetPrimitive()->Value()->UnPack());
    std::vector<schema::TensorT *> outputs;
//    nodeParser->Parse(cnode, node.get(), &outputs);
    SetOpInputNode(cnode, subGraph.get(), node.get());
    SetOpOutputNode(outputs, subGraph.get(), node.get());
    subGraph->nodes.emplace_back(std::move(node));
  }
  // set graph input tensors
  for (auto node : graphInputNodes) {
    for (auto input : node->inputIndex) {
      auto tensor = subGraph->allTensors[input].get();
      if (tensor->data.empty()) {
        tensor->nodeType = schema::NodeType_Parameter;
        // tensor->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
        subGraph->inputIndex.emplace_back(input);
      }
    }
  }
  return subGraph.release();
}

void AnfToFb::SetOpInputNode(const CNodePtr &cnode, schema::MetaGraphT *subGraph, schema::CNodeT *fbNode) {
  if (cnode->inputs().size() <= 1) {
    return;
  }
  std::string cnodeName = GetCNodePrimitive(cnode->cast<CNodePtr>())->name();
  bool isGraphInput = true;
  for (int i = 1; i < (int)cnode->inputs().size(); i++) {
    auto inputNode = cnode->input(i);
    if (inputNode->isa<CNode>()) {
      isGraphInput = false;
      std::string inputName = inputNode->fullname_with_scope();
      if (nodeIdMap.find(inputName) != nodeIdMap.end()) {
        fbNode->inputIndex.emplace_back(nodeIdMap[inputName]);
      }
    } else if (inputNode->isa<Parameter>()) {
      MS_ASSERT(false);
//      auto paramNode = inputNode->cast<ParameterPtr>();
//      if (paramNode->name().empty()) {
//        paramNode->set_name(cnodeName + "_i:" + std::to_string(i - 1));
//      }
//      if (nodeIdMap.find(paramNode->name()) != nodeIdMap.end()) {
//        fbNode->inputIndex.emplace_back(nodeIdMap[paramNode->name()]);
//        continue;
//      }
//      auto paramTensor = std::make_unique<schema::TensorT>();
//      auto abstract = std::dynamic_pointer_cast<abstract::AbstractTensor>(paramNode->abstract());
//      paramTensor->dataType = paramNode->Type()->type_id();
//      paramTensor->dataType = schema::NodeType_Parameter;
//      if (abstract != nullptr) {
//        paramTensor->dims = abstract->shape()->shape();
//      }
//      auto paramValue = std::dynamic_pointer_cast<ParamValuePy>(paramNode->default_param());
//      if (paramValue != nullptr) {
//        paramTensor->dataType = schema::NodeType_ValueNode;
//        auto paramArray = (py::array)paramValue->value();
//        paramTensor->data.resize(paramArray.nbytes());
//        memcpy(paramTensor->data.data(), paramArray.data(), paramArray.nbytes());
//      }
//      nodeIdMap[paramNode->fullname_with_scope()] = subGraph->allTensors.size();
//      fbNode->inputIndex.emplace_back(subGraph->allTensors.size());
//      subGraph->allTensors.emplace_back(std::move(paramTensor));
    }
  }

  if (isGraphInput) {
    graphInputNodes.emplace_back(fbNode);
  }
}

void AnfToFb::SetOpOutputNode(const std::vector<schema::TensorT *> &outputTensors, schema::MetaGraphT *graph,
                              schema::CNodeT *cnode) {
  std::string cnodeName = cnode->name;
  if (!outputTensors.empty()) {
    int i = 0;
    for (auto outputTensor : outputTensors) {
      std::string name = cnodeName + "_o:" + std::to_string(i);
      nodeIdMap[name] = graph->allTensors.size();
      cnode->outputIndex.emplace_back(graph->allTensors.size());
      graph->allTensors.emplace_back(outputTensor);
      i++;
    }
    return;
  }
  auto msTensor = new schema::TensorT();
  cnode->outputIndex.emplace_back(graph->allTensors.size());
  nodeIdMap[cnodeName] = graph->allTensors.size();
  graph->allTensors.emplace_back(msTensor);
}

schema::MetaGraphT *RunAnfToFb(const FuncGraphPtr &funcGraph) {
  AnfToFb anfToFb;
  return anfToFb.Convert(funcGraph);
}

schema::MetaGraphT *RunAnfToFb2(const FuncGraphPtr &funcGraph) {
  AnfToFb anfToFb;
  return anfToFb.Convert2(funcGraph);
}
}  // namespace mindspore::lite
